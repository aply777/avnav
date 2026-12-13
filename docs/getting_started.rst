Getting Started
===============

Requirements
------------

* Python 3.12
* Webots R2025a, for the simulator demonstration only. The library, its tests and its
  documentation build without any simulator installed.

Installation
------------

Create and activate an isolated Python environment before installing the project. On macOS
or Linux:

.. code-block:: bash

   git clone https://github.com/USYD-avnav/26-S2-Assignment1-Group6.git
   cd 26-S2-Assignment1-Group6
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"

On Windows PowerShell, activate the same environment with:

.. code-block:: powershell

   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"

The learned segmentation and object-detection backends are optional because their PyTorch
dependencies and model weights are not needed by the default tests. Install them on a machine
that will run perception inference or the live demonstration:

.. code-block:: bash

   pip install -e ".[dev,inference]"

The first learned-model run downloads the pinned public weights and then reuses the local
cache. Complete that download before a presentation rather than depending on venue Wi-Fi.

Verifying the installation
--------------------------

.. code-block:: bash

   ruff check .
   ruff format --check .
   pytest -m "not inference and not webots"
   sphinx-build -b html -W --keep-going docs docs/_build/html

Worked example
--------------

The core is a passive engine: the adapter owns the loop and hands it one frame at a time.
Constructing a frame by hand therefore exercises the package boundary without a simulator.
Because this artificial frame has no camera calibration or visible lane, the expected safe
response is braking rather than a successful perception result.

.. code-block:: python

   import numpy as np
   from avnav.core.common import SensorFrame
   from avnav.core.pipeline import Pipeline

   frame = SensorFrame(
       frame_id=0,
       timestamp=0.0,
       rgb=np.zeros((240, 320, 3), dtype=np.uint8),
       speed=0.0,
   )

   command = Pipeline().process(frame)
   print(command.steering, command.throttle, command.brake)

Running the Webots demonstration
--------------------------------

Install Webots R2025a and the ``inference`` dependencies above. Open one of the project worlds
in Webots before starting the external controller. For the presentation-friendly perception
view, use ``worlds/avnav_sign_demo.wbt``. It contains deliberately dense, front-facing signs
and is suitable for showing detection and segmentation integration; it is not a held-out
accuracy benchmark or evidence of stable autonomous bend following.

On macOS, activate the project environment and launch the controller with:

.. code-block:: bash

   source .venv/bin/activate
   export WEBOTS_HOME=/Applications/Webots.app
   "$WEBOTS_HOME/Contents/MacOS/webots-controller" \
     --robot-name=vehicle tools/run_webots_pipeline.py \
     --perception-hz 5 --semantic-hz 5 --log-every 25

On Windows PowerShell, the equivalent command for the default Webots installation is:

.. code-block:: powershell

   .\.venv\Scripts\Activate.ps1
   $env:WEBOTS_HOME = "C:\Program Files\Webots"
   & "$env:WEBOTS_HOME\msys64\mingw64\bin\webots-controller.exe" `
     --robot-name=vehicle tools/run_webots_pipeline.py `
     --perception-hz 5 --semantic-hz 5 --log-every 25

The normal demonstration uses 5 Hz object/sign perception and 5 Hz semantic segmentation
while control runs on every Webots timestep. ``--semantic-hz 1`` is retained only to reproduce
the documented stale-estimate failure and should not be used as the presentation default.

The controller prints the selected inference devices and periodic pipeline telemetry. The
telemetry contains runtime perception and control outputs only; simulator recognition labels
are not fed into the control path. Unless ``--no-windows`` is supplied, two OpenCV windows show
RGB detections/control status and the semantic mask. Useful optional arguments are:

``--save-preview PATH``
   Save the first combined RGB and segmentation preview as a PNG.

``--debug-dir PATH``
   Save aligned RGB, semantic, lane-geometry and telemetry evidence on each fresh semantic
   sample. Use an ignored output directory and do not commit generated runs.

``--no-windows``
   Disable display windows for an unattended diagnostic run.

The live command verifies the adapter-to-pipeline connection but does not yet prove reliable
bend following. The known failure, measured evidence and required four-of-five validation
protocol are recorded in
`the closed-loop limitation report <https://github.com/USYD-avnav/26-S2-Assignment1-Group6/blob/main/docs/live_lane_following_failure.md>`_.
Until that protocol passes, describe the sign world as a perception/integration demonstration,
not as a validated autonomous drive.

Offline worked examples
-----------------------

The committed Week 7 notebook replays all workstreams and stores its outputs in
``examples/week7_presentation.ipynb``. Stream C also has a simulator-free example in
``examples/stream_c_signs_and_speed.md`` that reproduces traffic-sign metrics and demonstrates
the speed-planning arbitration rule. See
`the examples index <https://github.com/USYD-avnav/26-S2-Assignment1-Group6/tree/main/examples>`_
for the commands and documented limitations.
