"""Loopback-only WebRTC test source using real recorded video/rlog fixtures."""
import argparse
import asyncio
import base64
from fractions import Fraction
import json
import logging
from pathlib import Path
import struct
import time

import av
from aiohttp import web
from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription, VideoStreamTrack, RTCBundlePolicy


class Replay:
    def __init__(self,args):
        self.args=args
        self.fixture=json.loads(args.fixture.read_text())
        self.peers=set()
        self.sockets=set()
        self.requests=[]
        self.pause_used=False

    async def stream(self,request):
        body=await request.json()
        required={'cameras':['road'],'bridge_services_in':[],'bridge_services_out':[],
                  'takeover':False,'carrot_state':True}
        if any(body.get(k)!=v for k,v in required.items()):
            raise web.HTTPBadRequest(text='Observer requested an unexpected capability')
        self.requests.append({k:v for k,v in body.items() if k!='sdp'})
        if self.args.busy_first and len(self.requests)==1:
            return web.json_response({'code':'carrot_vision_busy'},status=409)
        pc=RTCPeerConnection(RTCConfiguration(iceServers=[],bundlePolicy=RTCBundlePolicy.MAX_BUNDLE))
        self.peers.add(pc)
        source=RecordedTrack(self)
        sender=pc.addTrack(source)
        source.sender=sender

        @pc.on('datachannel')
        def channel_ready(channel):
            source.channel=channel

        @pc.on('connectionstatechange')
        async def closed():
            if pc.connectionState in ('failed','closed'):
                source.close_source()
                self.peers.discard(pc)

        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=body['sdp'],type='offer'))
            answer=await pc.createAnswer()
            await pc.setLocalDescription(answer)
            return web.json_response({'sdp':pc.localDescription.sdp,'type':'answer'})
        except BaseException:
            await pc.close()
            source.close_source()
            self.peers.discard(pc)
            raise

    async def metadata(self,request):
        if set(request.query.get('services','').split(','))-{'carState','modelV2','roadCameraState','radarState','liveCalibration'}:
            raise web.HTTPBadRequest()
        ws=web.WebSocketResponse(heartbeat=10)
        await ws.prepare(request)
        await ws.send_json({'type':'hello','mode':'carrot-state-v1'})
        self.sockets.add(ws)
        try:
            async for message in ws:
                if message.type==web.WSMsgType.ERROR:
                    break
        finally:
            self.sockets.discard(ws)
        return ws

    async def publish(self,packet):
        for socket in tuple(self.sockets):
            try:
                await socket.send_bytes(packet)
            except (ConnectionError,RuntimeError):
                self.sockets.discard(socket)

    async def status(self,request):
        return web.json_response({'ok':True,'device':{'is_onroad':not self.args.offroad,
                                                       'carrot_vision_enabled':1}})

    async def cleanup(self,app):
        await asyncio.gather(*(peer.close() for peer in tuple(self.peers)),return_exceptions=True)
        self.args.audit.write_text(json.dumps({'simulation':True,'requests':self.requests,
                                             'pause_used':self.pause_used},indent=2))


class RecordedTrack(VideoStreamTrack):
    def __init__(self,owner):
        super().__init__()
        self.owner=owner
        self.container=av.open(str(owner.args.video))
        self.frames=iter(self.container.decode(video=0))
        self.index=0
        self.begin=None
        self.sender=self.channel=None
        self.previous=None
        self.source_closed=False

    def close_source(self):
        if not self.source_closed:
            self.source_closed=True
            self.container.close()
            self.stop()

    async def recv(self):
        if self.previous is not None and self.channel is not None and self.channel.readyState=='open':
            timestamp=getattr(self.sender,'_RTCRtpSender__rtp_timestamp',None)
            if timestamp is not None:
                self.channel.send(struct.pack('>4sII',b'CVF1',self.previous,int(timestamp)&0xffffffff))
        if self.begin is None:
            self.begin=time.monotonic()
        if self.index==self.owner.args.pause_at and not self.owner.pause_used:
            self.owner.pause_used=True
            await asyncio.sleep(4)
        await asyncio.sleep(max(0,self.begin+self.index*.05-time.monotonic()))
        try:
            frame=next(self.frames)
        except StopIteration:
            # Wait instead of fabricating new frames when the recording ends.
            await asyncio.sleep(10)
            self.close_source()
            raise
        row=self.owner.fixture['frames'][self.index]
        if row['index']!=self.index:
            raise ValueError('Fixture source index gap')
        frame.pts=row['frame_id']*4500  # deliberately nonzero RTP origin
        frame.time_base=Fraction(1,90000)
        self.previous=row['frame_id']
        await self.owner.publish(base64.b64decode(row['compact_b64']))
        self.index+=1
        return frame


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--port',type=int,default=7001)
    p.add_argument('--pause-at',type=int,default=-1)
    p.add_argument('--busy-first',action='store_true')
    p.add_argument('--offroad',action='store_true')
    p.add_argument('--rtc-debug',action='store_true')
    args=p.parse_args()
    if args.rtc_debug:
        logging.basicConfig(level=logging.DEBUG)
    replay=Replay(args)
    app=web.Application()
    app.router.add_post('/stream',replay.stream)
    app.router.add_get('/ws/compact_state',replay.metadata)
    app.router.add_get('/api/vision_test/status',replay.status)
    app.on_cleanup.append(replay.cleanup)
    web.run_app(app,host='127.0.0.1',port=args.port,print=None)


if __name__=='__main__':
    main()
