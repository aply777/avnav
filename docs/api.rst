API Reference
=============

Shared data structures
----------------------

.. automodule:: avnav.core.common.types

Core engine
-----------

.. automodule:: avnav.core.pipeline

Perception
----------

.. automodule:: avnav.core.perception.segmenter
.. automodule:: avnav.core.perception.lane_tracker
.. automodule:: avnav.core.perception.classical_lane
.. automodule:: avnav.core.perception.detector
.. automodule:: avnav.core.perception.distance
.. automodule:: avnav.core.perception.sign_recogniser
.. automodule:: avnav.core.perception.traffic_light_classifier

Localisation
------------

.. automodule:: avnav.core.localisation.ego_motion
.. automodule:: avnav.core.localisation.map_position
.. automodule:: avnav.core.localisation.pose_history
.. automodule:: avnav.core.localisation.latency

Navigation
----------

.. automodule:: avnav.core.navigation.local_lane_map
.. automodule:: avnav.core.navigation.overtaker
.. automodule:: avnav.core.navigation.speed_planner
.. automodule:: avnav.core.navigation.route_planner
.. automodule:: avnav.core.navigation.zebra_crossings
.. automodule:: avnav.core.navigation.stop_manoeuvre
.. automodule:: avnav.core.navigation.sign_rule_state
.. automodule:: avnav.core.navigation.red_light_rule_state
.. automodule:: avnav.core.navigation.zebra_rule_state

Control
-------

.. automodule:: avnav.core.control.pid_controller
.. automodule:: avnav.core.control.mpc_controller

Evaluation
----------

.. automodule:: avnav.core.evaluation.metrics
.. automodule:: avnav.core.evaluation.tracking

Adapters
--------

.. automodule:: avnav.adapters.gps_receiver
.. automodule:: avnav.adapters.webots_adapter
.. automodule:: avnav.adapters.webots_hud
.. automodule:: avnav.adapters.webots_minimap
