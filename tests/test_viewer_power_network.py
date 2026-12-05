import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'app-source' if (ROOT/'app-source').is_dir() else ROOT))
from aiohttp.test_utils import TestClient, TestServer
from tools.sidevision import viewer_network as network, mobile_setup as setup, mobile_setup_ui as ui, app_update_ui, wifi_view


class PowerTests(unittest.TestCase):
    def manager(self, transaction=False, blocked=False, command_error=False):
        calls=[]
        @contextmanager
        def lock(root):
            calls.append('lock');yield;calls.append('unlock')
        def gate():
            calls.append('fresh_gate')
            if blocked:raise RuntimeError('vehicle moving or assistance engaged')
            return 'parked_gear'
        def command(*args):
            calls.append(args)
            if command_error:raise RuntimeError('poweroff command failed')
        m=SimpleNamespace(update_lock=lock,state=lambda r:{'transaction':transaction},MaintenanceGate=lambda:gate,
            boot_id=lambda:'boot-a',durable=lambda path,data:calls.append((path.name,data.copy())),command=command)
        return m,calls

    def test_shutdown_requires_fresh_gate_and_graceful_fixed_command(self):
        m,calls=self.manager();result=setup.shutdown(Path('/data'),m)
        self.assertEqual(result,{'shutdown_requested':True})
        self.assertEqual(calls[0:2],['lock','fresh_gate'])
        self.assertEqual(calls[2][0],'mobile-shutdown.json')
        self.assertEqual(calls[2][1]['state'],'requested')
        self.assertEqual(calls[3],('systemctl','poweroff'));self.assertEqual(calls[4],'unlock')

    def test_moving_or_engaged_or_stale_blocks_shutdown(self):
        m,calls=self.manager(blocked=True)
        with self.assertRaises(RuntimeError):setup.shutdown(Path('/data'),m)
        self.assertEqual(calls,['lock','fresh_gate'])

    def test_transaction_blocks_shutdown_before_gate_or_write(self):
        m,calls=self.manager(transaction=True)
        with self.assertRaises(ValueError):setup.shutdown(Path('/data'),m)
        self.assertEqual(calls,['lock'])

    def test_command_denial_records_failure_without_retry(self):
        m,calls=self.manager(command_error=True)
        with self.assertRaises(RuntimeError):setup.shutdown(Path('/data'),m)
        self.assertEqual(calls.count(('systemctl','poweroff')),1)
        self.assertEqual(calls[-1][1]['state'],'failed')

    def test_only_fixed_signed_helper_path(self):
        root=Path(tempfile.gettempdir()).absolute()/'signed-fixture-no-writes'
        filename=root/'app-updater/releases/2026.12.04.18/tools/sidevision/mobile_setup_ui.py'
        with patch.object(ui,'ROOT',root),patch.object(ui,'__file__',str(filename)),patch.object(ui,'plain',side_effect=lambda p:p):
            args,cwd=ui.fixed_command(root,'shutdown')
            self.assertEqual(args[-3:],['-m','tools.sidevision.mobile_setup','shutdown'])
            for action in ('poweroff --force','shutdown;reboot','shell'):
                with self.assertRaises(ValueError):ui.fixed_command(root,action)


class AddressTests(unittest.IsolatedAsyncioTestCase):
    async def test_filter_current_ipv4_only(self):
        self.assertEqual(network.addresses(['100.122.133.85','100.128.0.1','127.0.0.1','0.0.0.0','https://bad','100.122.133.85'],(network.VPN_NETWORK,)),['100.122.133.85'])
        self.assertEqual(network.addresses(['10.145.202.115','192.168.55.55','8.8.8.8','fe80::1',None],network.WIFI_NETWORKS),['10.145.202.115','192.168.55.55'])

    async def test_expiry_and_interface_change_clear_old_addresses(self):
        now=[10.];reader=Mock(return_value={'wifi':['10.1.1.2'],'vpn':['100.122.133.85']})
        state=network.NetworkAddresses(reader=reader,clock=lambda:now[0]);await state.refresh()
        self.assertTrue(state.local_vpn_address('100.122.133.85'))
        now[0]+=30;self.assertFalse(state.local_vpn_address('100.122.133.85'));self.assertEqual(state.snapshot()['wifi'],[])
        reader.return_value={'wifi':['172.29.77.188'],'vpn':[]};await state.refresh()
        self.assertEqual(state.snapshot()['wifi'],['172.29.77.188']);self.assertEqual(state.snapshot()['vpn'],[])

    async def test_failed_read_never_retains_stale_navigation(self):
        reader=Mock(return_value={'wifi':['10.1.1.2'],'vpn':['100.122.133.85']})
        state=network.NetworkAddresses(reader=reader);await state.refresh();reader.side_effect=OSError('unavailable');await state.refresh()
        self.assertEqual(state.snapshot()['wifi'],[]);self.assertEqual(state.snapshot()['vpn'],[])

    async def test_discovery_calls_read_only_cli_and_handles_denial(self):
        command=Mock(return_value=SimpleNamespace(stdout='100.122.133.85\n'))
        fake=Mock();fake.is_file.return_value=True;fake.__str__=Mock(return_value='/fixed/tailscale')
        with patch.object(network,'TAILSCALE',fake),patch.object(network,'current_wifi_addresses',return_value=['10.1.1.2']),patch.object(network.subprocess,'run',command):
            self.assertEqual(network.discover()['vpn'],['100.122.133.85'])
            self.assertEqual(command.call_args.args[0],['/fixed/tailscale','--socket=/run/tailscale/tailscaled.sock','ip','-4'])
            command.reset_mock();command.side_effect=PermissionError('denied')
            self.assertEqual(network.discover()['vpn'],[]);self.assertEqual(command.call_count,1)

    async def test_userspace_proxy_accepts_only_fresh_own_vpn_origin(self):
        now=[10.];state=network.NetworkAddresses(reader=lambda:{'wifi':[],'vpn':['100.122.133.85']},clock=lambda:now[0]);await state.refresh()
        def request(host,origin=None,local='127.0.0.1'):
            return SimpleNamespace(host=host,transport=SimpleNamespace(get_extra_info=lambda _: (local,8787)),
                app={'viewer_network':state},headers={'Origin':origin or 'http://'+host},content_type='application/json')
        self.assertTrue(app_update_ui.same_origin(request('100.122.133.85:8787')))
        self.assertFalse(app_update_ui.same_origin(request('100.111.1.1:8787')))
        self.assertFalse(app_update_ui.same_origin(request('100.122.133.85:8787','http://evil.invalid')))
        self.assertFalse(app_update_ui.same_origin(request('evil.invalid:8787')))
        self.assertFalse(app_update_ui.same_origin(request('10.1.1.2:8787')))
        self.assertTrue(app_update_ui.same_origin(request('10.1.1.2:8787',local='10.1.1.2')))
        now[0]+=31;self.assertFalse(app_update_ui.same_origin(request('100.122.133.85:8787')))


class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.executed=AsyncMock(return_value={'complete':True})
        self.patches=[patch.object(ui,'public_status',return_value={'supported':True,'complete':True,'boot_id':'boot-a'}),
            patch.object(ui,'worker',new=AsyncMock(return_value={'updating':False})),patch.object(ui,'execute',new=self.executed),
            patch.object(ui,'fixed_command',return_value=(['fixed'],Path('/fixed'))),
            patch.object(network,'discover',return_value={'wifi':['10.145.202.115'],'vpn':['100.122.133.85']})]
        for p in self.patches:p.start()
        self.client=TestClient(TestServer(wifi_view.application(wifi_view.Preview(),lambda:{'state':'starting','session':None},ui.ROOT)))
        await self.client.start_server();self.origin=str(self.client.make_url('/')).rstrip('/')

    async def asyncTearDown(self):
        await self.client.close()
        for p in reversed(self.patches):p.stop()

    async def post(self,body,origin=None):
        return await self.client.post('/api/setup',json=body,headers={'Origin':origin or self.origin})

    async def test_gets_never_power_off_or_mutate_network(self):
        for url in ('/','/api/network','/api/setup','/api/frame'):
            r=await self.client.get(url);self.assertEqual(r.status,200)
            self.assertEqual(r.headers['Cache-Control'],'no-store')
        self.executed.assert_not_awaited()
        self.assertEqual((await self.client.post('/api/network',json={'connect':'vpn'})).status,405)

    async def test_shutdown_explicit_and_failure_is_visible(self):
        self.executed.side_effect=ui.SetupFailure('주행보조 해제 필요','assistance_engaged')
        self.assertEqual((await self.post({'action':'shutdown'})).status,200);await asyncio.sleep(0)
        state=await (await self.client.get('/api/setup')).json()
        self.assertEqual(state['operation']['state'],'failed');self.assertEqual(state['operation']['action'],'shutdown')
        self.executed.assert_awaited_once_with(ui.ROOT,'shutdown')

    async def test_forged_origin_force_and_extra_parameters_rejected(self):
        self.assertEqual((await self.post({'action':'shutdown'},'http://evil.invalid')).status,403)
        for body in ({'action':'shutdown','force':True},{'action':'shutdown','command':'other'},{'action':'poweroff'}):
            self.assertEqual((await self.post(body)).status,400)
        self.executed.assert_not_awaited()

    async def test_update_transaction_prevents_shutdown(self):
        ui.worker.return_value={'updating':True}
        self.assertEqual((await self.post({'action':'shutdown'})).status,409);self.executed.assert_not_awaited()

    async def test_simultaneous_reboot_and_shutdown_launch_only_one(self):
        done=asyncio.Event()
        async def pending(*_):await done.wait()
        self.executed.side_effect=pending
        try:
            responses=await asyncio.gather(self.post({'action':'shutdown'}),self.post({'action':'reboot'}))
            self.assertEqual(sorted(r.status for r in responses),[200,409])
        finally:done.set();await asyncio.sleep(0)
        self.assertEqual(self.executed.await_count,1)


if __name__=='__main__':unittest.main(verbosity=2)
