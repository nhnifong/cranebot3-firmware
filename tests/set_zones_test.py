"""
Tests for zones edited in the UI arriving as a SetZones control item.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nf_robot.common.config_loader import create_default_config, save_config
from nf_robot.generated.nf import common, control, telemetry
from nf_robot.host.observer import AsyncObserver


def square(name, half, kind=common.ZoneKind.KEEP_OUT, **heights):
    return common.Zone(name=name, kind=kind, polygon=[
        common.Vec2(x=-half, y=-half), common.Vec2(x=half, y=-half),
        common.Vec2(x=half, y=half), common.Vec2(x=-half, y=half)], **heights)


class SetZonesTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        config = create_default_config()
        config.zones = [square('old', 0.5)]
        self.path = Path(self.tmp.name) / 'configuration.json'
        save_config(config, self.path)
        self.ob = AsyncObserver(terminate_with_ui=False, config_path=str(self.path), run_ortho=False,
                                serve_ui=False, rec_diagnostics=False)
        self.ob.zones.enforced = True

    async def asyncTearDown(self):
        self.tmp.cleanup()

    async def send(self, zones):
        """Dispatch a SetZones item; returns what was sent to the UI."""
        with patch.object(self.ob, 'send_ui') as send_ui:
            await self.ob._dispatch_update(control.ControlItem(set_zones=control.SetZones(zones=zones)))
        return [c.kwargs for c in send_ui.call_args_list]

    def saved_zones(self):
        return json.loads(self.path.read_text()).get('zones', [])

    async def test_valid_zones_are_saved_applied_and_echoed(self):
        sent = await self.send([square('bed', 1.0), square('room', 3.0, common.ZoneKind.KEEP_IN, z_min=0.0001)])
        self.assertEqual([z['name'] for z in self.saved_zones()], ['bed', 'room'])
        self.assertEqual([z.name for z in self.ob.config.zones], ['bed', 'room'])
        self.assertEqual([s.name for s in self.ob.zones.keep_out], ['bed'])
        self.assertEqual([s.name for s in self.ob.zones.keep_in], ['room'])
        echoed = [s['zones'] for s in sent if 'zones' in s]
        self.assertEqual(len(echoed), 1)
        self.assertIsInstance(echoed[0], telemetry.ZoneList)
        self.assertEqual([z.name for z in echoed[0].zones], ['bed', 'room'])

    async def test_wire_precision_is_rounded_away(self):
        # what a 32 bit float makes of 0.3 and 0.0001
        zone = square('bed', 0.30000001192092896, z_min=9.999999747378752e-05)
        zone.z_max = 1.2000000476837158
        await self.send([zone])
        saved = self.saved_zones()[0]
        self.assertEqual(saved['polygon'][0], {'x': -0.3, 'y': -0.3})
        self.assertEqual(saved['zMin'], 0.0001)
        self.assertEqual(saved['zMax'], 1.2)

    async def test_circle_is_rounded_too(self):
        zone = common.Zone(name='post', circle=common.Circle(
            center=common.Vec2(x=0.10000000149011612, y=-0.20000000298023224), radius=0.30000001192092896))
        await self.send([zone])
        circle = self.saved_zones()[0]['circle']
        self.assertEqual(circle, {'center': {'x': 0.1, 'y': -0.2}, 'radius': 0.3})

    async def test_an_invalid_zone_rejects_the_whole_edit(self):
        bad = common.Zone(name='bad', polygon=[common.Vec2(x=0, y=0), common.Vec2(x=1, y=0)])
        sent = await self.send([square('fine', 1.0), bad])
        self.assertEqual([z['name'] for z in self.saved_zones()], ['old'])
        self.assertEqual([z.name for z in self.ob.config.zones], ['old'])
        self.assertEqual([s.name for s in self.ob.zones.keep_out], ['old'])
        popups = [s['pop_message'] for s in sent if 'pop_message' in s]
        self.assertEqual(len(popups), 1)
        self.assertIn('bad', popups[0].message)
        # the UI is told what is really in force, so the rejected drag snaps back
        echoed = [s['zones'] for s in sent if 'zones' in s]
        self.assertEqual([z.name for z in echoed[0].zones], ['old'])

    async def test_an_empty_list_clears_every_zone(self):
        await self.send([])
        self.assertEqual(self.saved_zones(), [])
        self.assertEqual(self.ob.zones.keep_out, [])


if __name__ == '__main__':
    unittest.main()
