"""Exercise the real consume loop; synthetic decoded frames, no GPU or car."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).parent
from tools.sidevision import live,diagnostics,shadow_decision,wifi_view


def shadow_result(frame_id,available=True):
    if not available:return shadow_decision.unavailable('context_waiting')
    return {'schema':shadow_decision.SCHEMA,'available':True,'vehicle_control_enabled':False,
        'source_frame_id':frame_id,'source_timestamp_ns':1000000000,
        'reason':'shadow_replay','candidate_compared':True,'delta':{},'review_reasons':[],
        'candidate_plan':[[0.0]*3]*33,'baseline_plan':[[0.0]*3]*33,'coefficients':[0.0]*8}


async def consume_frames(consume,frames=1,available=True,on_ready=None):
    obj=live.Observer.__new__(live.Observer)
    obj.args=SimpleNamespace(max_fps=5)
    obj.stop=asyncio.Event();obj.frame_queue=asyncio.Queue(maxsize=1)
    obj.session_id='synthetic-session';obj.route_id='synthetic-route';obj.source_segment_index=0
    obj.started=time.monotonic();obj.last_result_at=None;obj.state='starting';obj.reason=''
    obj.state_counts={};obj.counts={name:0 for name in ('stale_dropped','gpu_deferred','processed','mapped_frames','exact_model_matches')}
    obj.preview=io.BytesIO();obj.disk_bytes=0;obj.processing=[];obj.local_latency=[]
    obj.recorder=None;obj.shadow_error=None;obj.shadow_log_at=0;obj.shadow_log_reason=None
    obj.status=lambda:None;obj.limits_ok=lambda:True;obj.gpu_allowed=lambda:True
    written=[];shown=[];results=[]
    obj.write=lambda r:written.append(copy.deepcopy(r))
    obj.sync=SimpleNamespace(frame_id=lambda rtp,now:rtp)
    obj.history=SimpleNamespace(associated=lambda fid,now:{'model_frame_id_exact':True})
    async def evaluate(record,masks,executor):
        result=shadow_result(record['source_frame_id'],available)
        results.append(copy.deepcopy(result));return result
    obj.shadow=SimpleNamespace(evaluate=evaluate)
    result={'width':32,'height':24,'detections':[],'raw_detections':[],
            'processing_ms':1.0,'_masks':None}
    obj.detector=SimpleNamespace(process=lambda *a:(dict(result),b'jpeg-placeholder'))
    preview=wifi_view.Preview()
    def publish(record,jpeg):
        shown.append(record);preview.publish(record,jpeg)
        if len(shown)==frames:obj.stop.set()
        else:obj.frame_queue.put_nowait((object(),time.monotonic(),obj.session_id,100+len(shown)))
    obj.publish_preview=publish
    if on_ready:await on_ready(obj,preview)
    obj.frame_queue.put_nowait((object(),time.monotonic(),obj.session_id,100))
    with ThreadPoolExecutor(max_workers=1) as pool:
        obj.executor=pool
        await asyncio.wait_for(consume(obj),timeout=max(3,frames*.3))
    return obj,shown,results,preview.snapshot({'state':obj.state,'session':obj.session_id})


class ConsumeRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_published_v6_reproduces_the_exact_video_error(self):
        source=HERE.parent/'jetson-update-progress-20261204/app-source/tools/sidevision/live.py'
        if not source.is_file():self.skipTest('Historical signed source supplied in release verification only')
        spec=importlib.util.spec_from_file_location('tools.sidevision._published_v6',source)
        previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
        with self.assertRaisesRegex(TypeError,"multiple values for keyword argument 'source_frame_id'"):
            await consume_frames(previous.Observer.consume)

    async def test_complete_comparison_reaches_preview_and_real_json_log(self):
        output=io.StringIO()
        with patch.dict(os.environ,{'SIDEVISION_DIAGNOSTICS':'1'}),redirect_stdout(output):
            obj,shown,results,preview=await consume_frames(live.Observer.consume)
        events=[json.loads(x) for x in output.getvalue().splitlines()]
        event=next(x for x in events if x.get('sidevision_event')=='shadow_decision')
        self.assertEqual(event['source_frame_id'],100)
        self.assertEqual(event['route_id'],'synthetic-route')
        self.assertEqual(event['session'],'synthetic-session')
        self.assertFalse(event['vehicle_control_enabled'])
        for key in ('candidate_plan','baseline_plan','coefficients'):self.assertNotIn(key,event)
        self.assertEqual(shown[0]['shadow_decision'],results[0])
        self.assertEqual(obj.counts['processed'],1);self.assertTrue(preview['fresh'])
        self.assertEqual(preview['frame']['source_frame_id'],100)

    async def test_unavailable_comparison_still_records_source_and_shows_video(self):
        output=io.StringIO()
        with patch.dict(os.environ,{'SIDEVISION_DIAGNOSTICS':'1'}),redirect_stdout(output):
            obj,shown,results,preview=await consume_frames(live.Observer.consume,available=False)
        event=next(json.loads(x) for x in output.getvalue().splitlines() if 'sidevision_event' in x)
        self.assertEqual(event['source_frame_id'],100);self.assertFalse(event['available'])
        self.assertEqual(obj.counts['processed'],1);self.assertTrue(preview['fresh'])

    async def test_disabled_diagnostic_sink_does_not_break_first_frame(self):
        with patch.dict(os.environ,{'SIDEVISION_DIAGNOSTICS':'0'}):
            obj,shown,results,preview=await consume_frames(live.Observer.consume)
        self.assertEqual(obj.counts['processed'],1);self.assertTrue(preview['fresh'])

    async def test_failed_optional_log_does_not_stop_frames_or_change_comparison(self):
        with (patch.object(diagnostics,'emit',side_effect=OSError('synthetic journal fault')) as emit,
              patch.object(live.logging,'exception') as log):
            obj,shown,results,preview=await consume_frames(live.Observer.consume,frames=4)
        self.assertEqual(obj.counts['processed'],4);self.assertTrue(shown)
        self.assertEqual([r['shadow_decision'] for r in shown],results)
        self.assertEqual(emit.call_count,1);log.assert_called_once()

    async def test_continuous_frames_keep_same_observer_and_primary_policy(self):
        from aiohttp.test_utils import TestClient,TestServer
        clients=[];tasks=[];responses=[]
        async def watch(obj,preview):
            client=TestClient(TestServer(wifi_view.application(preview,lambda:{'state':obj.state,'session':obj.session_id})))
            clients.append(client);await client.start_server()
            async def poll():
                while not obj.stop.is_set():
                    page=await client.get('/');self.assertEqual(page.status,200)
                    self.assertIn('id="rebootDevice"',await page.text())
                    api=await client.get('/api/frame');self.assertEqual(api.status,200)
                    responses.append(await api.json());await asyncio.sleep(.05)
            tasks.append(asyncio.create_task(poll()))
        try:
            with patch.object(diagnostics,'emit') as emit:
                obj,shown,results,preview=await consume_frames(live.Observer.consume,frames=30,on_ready=watch)
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            for client in clients:await client.close()
        self.assertEqual(obj.counts['processed'],30)
        self.assertEqual(len(shown),30);self.assertEqual(obj.state,'receiving')
        self.assertTrue(all(r['shadow_decision']['vehicle_control_enabled'] is False for r in shown))
        self.assertGreaterEqual(emit.call_count,5)
        self.assertGreaterEqual(len(responses),30)
        self.assertTrue(any(row['fresh'] for row in responses))



if __name__=="__main__":unittest.main()
