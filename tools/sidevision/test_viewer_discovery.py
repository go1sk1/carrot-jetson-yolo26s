"""Wi-Fi discovery must never advertise the USB or Ethernet address."""
import unittest
from . import viewer_discovery as discovery

def interface(name, address, **changes):
    value = {'ifname': name, 'operstate': 'UP', 'flags': ['UP', 'LOWER_UP'],
             'addr_info': [{'family': 'inet', 'local': address, 'prefixlen': 24, 'scope': 'global', 'preferred_life_time': 600}]}
    value.update(changes)
    return value

class AddressTests(unittest.TestCase):

    def test_real_jetson_interface_names_choose_wifi_not_ethernet_usb(self):
        devices = 'wlP1p1s0:wifi:connected\nenP8p1s0:ethernet:connected\nenxc230762f8190:ethernet:connected\n'
        interfaces = [interface('wlP1p1s0', '172.29.77.188'), interface('enP8p1s0', '192.168.55.55'), interface('enxc230762f8190', '192.168.60.213')]
        self.assertEqual(discovery.select_wifi_addresses(devices, interfaces), ['172.29.77.188'])

    def test_wifi_loss_and_stale_address_remove_all_urls(self):
        for devices, entry in [('wlan0:wifi:disconnected', interface('wlan0', '10.1.2.3')), ('wlan0:wifi:connected', interface('wlan0', '10.1.2.3', flags=['UP'])), ('wlan0:wifi:connected', interface('wlan0', '10.1.2.3', operstate='DOWN'))]:
            self.assertEqual(discovery.select_wifi_addresses(devices, [entry]), [])
        entry = interface('wlan0', '10.1.2.3')
        entry['addr_info'][0]['preferred_life_time'] = 0
        self.assertEqual(discovery.select_wifi_addresses('wlan0:wifi:connected', [entry]), [])

    def test_no_non_wifi_loopback_public_usb_network_broadcast_or_link_local(self):
        for address in ['127.0.0.1', '0.0.0.0', '8.8.8.8', '169.254.1.2', '224.0.0.1', '192.168.60.213', '10.1.2.0', '10.1.2.255']:
            with self.subTest(address=address):
                self.assertEqual(discovery.select_wifi_addresses('wlan0:wifi:connected', [interface('wlan0', address)]), [])

    def test_changed_address_is_not_cached(self):
        before = discovery.select_wifi_addresses('wlan0:wifi:connected', [interface('wlan0', '10.145.202.115')])
        after = discovery.select_wifi_addresses('wlan0:wifi:connected', [interface('wlan0', '172.20.10.2')])
        self.assertEqual(before, ['10.145.202.115'])
        self.assertEqual(after, ['172.20.10.2'])

    def test_multiple_addresses_bounded_and_deduplicated(self):
        entry = interface('wlan0', '10.1.2.3')
        entry['addr_info'] *= 2
        entry['addr_info'] += [dict(entry['addr_info'][0], local=f'10.1.2.{n}') for n in range(4, 11)]
        self.assertEqual(discovery.select_wifi_addresses('wlan0:wifi:connected', [entry]), ['10.1.2.3', '10.1.2.4', '10.1.2.5', '10.1.2.6'])

    def test_only_private_comma_endpoint_accepts_announcements(self):
        self.assertEqual(discovery.announcement_url('http://192.168.60.1:7000/'), 'http://192.168.60.1:7000/api/sidevision/viewer')
        for value in ['https://192.168.60.1:7000', 'http://192.168.55.1:7000', 'http://192.168.60.1:7000/other', 'http://user:pass@192.168.60.1:7000', 'http://192.168.60.1:7000?url=external', 'http://127.0.0.1:7000']:
            with self.subTest(endpoint=value), self.assertRaises(ValueError):
                discovery.announcement_url(value)
