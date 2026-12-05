"""Read-only viewer addresses; no Wi-Fi, VPN, route, or DNS mutations."""
import asyncio
from ipaddress import IPv4Address, IPv4Network
import os
from pathlib import Path
import subprocess
import time

from aiohttp import web
from .viewer_discovery import current_wifi_addresses

TAILSCALE = Path('/run/carrot-data/tailscale/bin/tailscale')
SOCKET = '/run/tailscale/tailscaled.sock'
VPN_NETWORK = IPv4Network('100.64.0.0/10')
WIFI_NETWORKS = tuple(IPv4Network(n) for n in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16'))


def addresses(values, networks):
    if not isinstance(values, (list, tuple)) or len(values) > 32:
        return []
    result = set()
    for value in values:
        try:
            address = IPv4Address(value) if isinstance(value, str) else None
            if address is not None and any(address in network for network in networks):
                result.add(address)
        except ValueError:
            pass
    return [str(value) for value in sorted(result)[:4]]


def discover():
    """The official CLI's read-only ip command works with kernel or userspace VPN."""
    result = {'wifi': [], 'vpn': [], 'errors': {}}
    try:
        result['wifi'] = addresses(current_wifi_addresses(), WIFI_NETWORKS)
    except (OSError, ValueError, subprocess.SubprocessError):
        result['errors']['wifi'] = 'Wi-Fi 주소를 확인하지 못했습니다.'
    if not TAILSCALE.is_file():
        result['errors']['vpn'] = 'Tailscale이 설치되지 않았습니다.'
        return result
    try:
        reply = subprocess.run([str(TAILSCALE), '--socket='+SOCKET, 'ip', '-4'],
            capture_output=True, text=True, timeout=2, check=True,
            env=dict(os.environ, LC_ALL='C'))
        if len(reply.stdout) > 512:
            raise ValueError('Oversized address result')
        result['vpn'] = addresses(reply.stdout.splitlines(), (VPN_NETWORK,))
    except (OSError, ValueError, subprocess.SubprocessError):
        # Do not change privileges, daemon configuration, or login state.
        result['errors']['vpn'] = 'Tailscale 주소를 확인하지 못했습니다.'
    return result


class NetworkAddresses:
    def __init__(self, port=8787, reader=None, clock=time.monotonic):
        if type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError('Invalid viewer port')
        self.port, self.reader, self.clock = port, reader or discover, clock
        self.value = {'wifi': [], 'vpn': [], 'errors': {}}
        self.updated = None

    async def refresh(self):
        try:
            value = await asyncio.to_thread(self.reader)
            self.value = {'wifi': addresses(value.get('wifi'), WIFI_NETWORKS),
                          'vpn': addresses(value.get('vpn'), (VPN_NETWORK,)),
                          'errors': {k:str(v)[:120] for k,v in value.get('errors',{}).items() if k in ('wifi','vpn')}}
        except (OSError, ValueError, TypeError, AttributeError):
            self.value = {'wifi': [], 'vpn': [], 'errors': {'wifi':'주소 확인 실패','vpn':'주소 확인 실패'}}
        self.updated = self.clock()

    def snapshot(self):
        age = None if self.updated is None else self.clock()-self.updated
        fresh = age is not None and 0 <= age < 30
        return {'schema':'sidevision-viewer-network-v1', 'port':self.port, 'fresh':fresh,
                'wifi':self.value['wifi'] if fresh else [], 'vpn':self.value['vpn'] if fresh else [],
                'errors':self.value['errors'], 'age_ms':None if age is None else round(age*1000)}

    def local_vpn_address(self, address):
        return str(address) in self.snapshot()['vpn']


def add_routes(app, port):
    state = NetworkAddresses(port)
    app['viewer_network'] = state

    async def status(request):
        return web.json_response(state.snapshot())

    async def lifecycle(app):
        async def loop():
            while True:
                await state.refresh()
                await asyncio.sleep(10)
        task = asyncio.create_task(loop())
        yield
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    app.router.add_get('/api/network', status)
    app.cleanup_ctx.append(lifecycle)
