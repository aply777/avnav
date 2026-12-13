"""Safe smoke test for the Webots adapter. Workstream E.

Drives the ego vehicle with :class:`~avnav.adapters.webots_adapter.WebotsAdapter`
for a few seconds and prints sensor statistics, proving that ``connect`` / ``read`` /
``write`` work end to end without any perception module. Safe means: slow, gentle,
and short enough to stay on the straight of the demo worlds.

Run as an extern controller against a running Webots instance (an avnav world whose
ego car has an ``<extern>`` controller):

    webots-controller.exe --robot-name=vehicle tools/webots_adapter_smoke.py

The ego is addressed explicitly because the automatic single-robot selection proved
unreliable with the R2025a launcher on Windows (see ``docs/a1/E-test.md``).
"""

from __future__ import annotations

import math
import sys

import numpy as np

from avnav.adapters.webots_adapter import WebotsAdapter
from avnav.core.common import ControlCommand

TIMESTEP_S = 0.01  # 10 ms, matching the worlds' basicTimeStep
DRIVING_SECONDS = 8.0
BRAKING_SECONDS = 2.0
THROTTLE = 0.4
STEERING_AMPLITUDE = 0.15  # gentle weave; the road ahead is straight
STOPPED_THRESHOLD_MPS = 0.5
"""Below this final speed the smoke test considers the vehicle stopped."""

adapter = WebotsAdapter()
adapter.connect()
print("connected: camera and range finder enabled")

peak_speed = 0.0
steps = int(DRIVING_SECONDS / TIMESTEP_S)
for i in range(steps):
    frame = adapter.read()
    if frame is None:
        print("simulation ended early")
        break
    peak_speed = max(peak_speed, frame.speed)
    if i % 100 == 0 or i == steps - 1:
        nan_fraction = float(np.isnan(frame.depth).mean())
        print(
            f"t={frame.timestamp:6.1f}s frame={frame.frame_id} "
            f"speed={frame.speed:5.2f} m/s rgb={frame.rgb.shape} depth_nan={nan_fraction:.1%}"
        )
    cycles = 2.0
    adapter.write(
        ControlCommand(
            steering=STEERING_AMPLITUDE * math.sin(2.0 * math.pi * i / steps * cycles),
            throttle=THROTTLE,
            brake=0.0,
        )
    )
print(f"peak speed reached: {peak_speed:.2f} m/s")

print(f"braking to a stop over {BRAKING_SECONDS:.0f} s")
for _ in range(int(BRAKING_SECONDS / TIMESTEP_S)):
    if adapter.read() is None:
        break
    adapter.write(ControlCommand(steering=0.0, throttle=0.0, brake=1.0))

# Read one more frame to observe the settled speed; the brake intensity from the loop
# still holds, so this measures whether the vehicle actually stopped. A simulation
# that ends before this frame was never observed stopping, which must fail the test
# rather than be read as a convenient zero.
final = adapter.read()
if final is None:
    print("FAIL: simulation ended before the final stop could be observed")
    sys.exit(1)
final_speed = final.speed
print(f"final speed: {final_speed:.2f} m/s")
if final_speed > STOPPED_THRESHOLD_MPS:
    print(
        f"FAIL: vehicle did not stop below {STOPPED_THRESHOLD_MPS:.1f} m/s ({final_speed:.2f} m/s)"
    )
    sys.exit(1)
print("adapter smoke test finished")
