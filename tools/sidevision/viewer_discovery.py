"""Announce current Wi-Fi viewer addresses over the existing private USB network."""
import asyncio
from ipaddress import IPv4Address, IPv4Network
import json
import logging
import os
import re
import subprocess
from urllib.parse import urlsplit

import aiohttp

SCHEMA = 'sidevision-viewer-v1'
NETWORKS = tuple(IPv4Network(n) for n in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '100.64.0.0/10'))
USB_NETWORK = IPv4Network('192.168.60.0/24')


def select_wifi_addresses(device_status, interfaces):
    """Use connected Wi-Fi devices only; never advertise Ethernet, USB or VPN IPs."""
    devices = set()
    for line in device_status.splitlines()[:64]:
        parts = line.split(':', 2)
        if len(parts) == 3 and parts[1] == 'wifi' and parts[2] in ('connected', 'connected (externally)'):
            if re.fullmatch(r'[A-Za-z0-9_.-]{1,15}', parts[0]):
                devices.add(parts[0])
    if not isinstance(interfaces, list) or len(interfaces) > 64:
        raise ValueError('Invalid network interface list')
    addresses = set()
    for interface in interfaces:
        if not isinstance(interface, dict) or interface.get('ifname') not in devices:
            continue
        flags, entries = interface.get('flags'), interface.get('addr_info')
        if not isinstance(flags, list) or not isinstance(entries, list):
            continue
        if interface.get('operstate') != 'UP' or not {'UP', 'LOWER_UP'} <= set(flags):
            continue
        for entry in entries[:32]:
            if not isinstance(entry, dict):
                continue
            if entry.get('family') != 'inet' or entry.get('scope') != 'global' or entry.get('preferred_life_time') == 0:
                continue
            try:
                address = IPv4Address(entry['local'])
                prefix = entry['prefixlen']
                if type(prefix) is not int or not 1 <= prefix <= 30:
                    continue
                network = IPv4Network((address, prefix), strict=False)
                if address in (network.network_address, network.broadcast_address) or address in USB_NETWORK:
                    continue
                if any(address in net for net in NETWORKS):
                    addresses.add(address)
            except (KeyError, ValueError, TypeError):
                continue
    return [str(address) for address in sorted(addresses)[:4]]


def current_wifi_addresses():
    env = dict(os.environ, LC_ALL='C')
    def read(command):
        result = subprocess.run(command, capture_output=True, text=True, timeout=2, check=True, env=env)
        if len(result.stdout) > 65536:
            raise ValueError('Network status too large')
        return result.stdout
    devices = read(['nmcli', '-t', '--escape', 'no', '-f', 'DEVICE,TYPE,STATE', 'device', 'status'])
    interfaces = json.loads(read(['ip', '-j', '-4', 'address', 'show', 'up']))
    return select_wifi_addresses(devices, interfaces)


def announcement_url(endpoint):
    parsed = urlsplit(endpoint)
    if (parsed.scheme != 'http' or parsed.hostname != '192.168.60.1' or parsed.port != 7000
            or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ('', '/')):
        raise ValueError('Viewer discovery requires the existing private Comma USB endpoint')
    return 'http://192.168.60.1:7000/api/sidevision/viewer'


async def send_announcement(session, url, port, addresses):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError('Invalid viewer port')
    payload = {'schema': SCHEMA, 'port': port, 'wifi_ipv4': addresses}
    async with session.post(url, json=payload, allow_redirects=False) as response:
        # Older Comma branches do not have this optional endpoint.
        if response.status not in (200, 404):
            raise OSError(f'Viewer announcement HTTP {response.status}')


async def announce_loop(endpoint, port):
    try:
        url = announcement_url(endpoint)
    except ValueError:
        logging.info('Viewer QR discovery disabled for a non-USB endpoint')
        return
    failed = False
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2), trust_env=False) as session:
        while True:
            try:
                try:
                    addresses = await asyncio.to_thread(current_wifi_addresses)
                except (OSError, ValueError, subprocess.SubprocessError):
                    addresses = []  # Clear a prior address after Wi-Fi/query failure.
                await send_announcement(session, url, port, addresses)
                failed = False
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError):
                if not failed:
                    logging.info('Viewer QR discovery waiting for Comma USB connection')
                failed = True
            await asyncio.sleep(5)
