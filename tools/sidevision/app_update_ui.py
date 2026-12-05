"""Read notifications and request fixed signed-update actions through a local worker."""
import asyncio
import ipaddress
import json
from pathlib import Path
from aiohttp import web


async def worker(root, message):
    reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(Path(root)/'app-updater/control.sock')), 3)
    try:
        writer.write(json.dumps(message).encode()+b'\n'); await writer.drain()
        data = await asyncio.wait_for(reader.readline(), 5)
        if len(data) > 16384: raise ValueError('Oversized update status')
        result = json.loads(data)
        if not result.get('ok'): raise ValueError(result.get('error', '업데이트 요청 실패'))
        return result['result']
    finally:
        writer.close(); await writer.wait_closed()


def same_origin(request):
    # Mutations only from the direct-IP viewer page. Reject cross-site forms and
    # DNS rebinding; viewing the camera still requires no password or code.
    host = request.host
    try:
        ip = ipaddress.ip_address(host.rsplit(':', 1)[0])
        local = ipaddress.ip_address(request.transport.get_extra_info('sockname')[0])
    except (ValueError, TypeError, AttributeError): return False
    # Official userspace Tailscale forwards incoming TCP to loopback. Trust only
    # this device's freshly read VPN IP, never arbitrary 100.64/10 Host headers.
    network = request.app.get('viewer_network')
    local_address = ip == local or (local.is_loopback and network is not None and network.local_vpn_address(ip))
    return (local_address and request.headers.get('Origin') == 'http://' + host
            and request.content_type == 'application/json')


def add_routes(app, root):
    async def status(request):
        try:
            result=await worker(root, {'action': 'status'})
            from .mobile_manager import progress_status
            if 'progress' not in result:result['progress']=progress_status(Path(root))
            result.setdefault('progress_supported',False)
            from .mobile_manager import automatic_enabled
            if 'automatic' not in result:
                result['automatic']={'supported':False,'phase':'manager_pending',
                    'message':'자동 업데이트 관리자 준비 대기 · 정차·주행보조 해제 후 자동 설정합니다.'}
            result['automatic']['enabled']=automatic_enabled(Path(root))
            return web.json_response(result)
        except (OSError, asyncio.TimeoutError, ValueError):
            return web.json_response({'installed': None, 'available': False, 'unavailable': True})
    async def action(request):
        if not same_origin(request): return web.json_response({'error': '이 화면의 버튼으로 요청하세요.'}, status=403)
        try:data = await request.json()
        except (ValueError,TypeError):return web.json_response({'error':'잘못된 요청입니다.'},status=400)
        if isinstance(data,dict) and data.get('action')=='automatic':
            if set(data)!={'action','enabled'} or type(data['enabled']) is not bool:
                return web.json_response({'error':'잘못된 자동 업데이트 설정입니다.'},status=400)
            from .mobile_manager import durable
            try:
                durable(Path(root)/'sessions/app-auto-policy.json',{'schema':1,'enabled':data['enabled']})
                return web.json_response({'accepted':True,'enabled':data['enabled']})
            except OSError:
                return web.json_response({'error':'자동 업데이트 설정 저장에 실패했습니다.'},status=503)
        if not isinstance(data, dict) or data.get('action') not in ('check', 'update', 'rollback') or set(data) - {'action', 'version'}:
            return web.json_response({'error': '지원하지 않는 요청입니다.'}, status=400)
        try: return web.json_response(await worker(root, data))
        except (OSError, asyncio.TimeoutError, ValueError) as error:
            return web.json_response({'error': str(error)}, status=503)
    app.router.add_get('/api/update', status)
    app.router.add_post('/api/update', action)
