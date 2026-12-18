"""Stage registry, in pipeline order.

Each stage module defines:
  NAME      short name used on the CLI
  REQUIRES  files in the run directory it needs (checked before running)
  OPTIONAL  files it uses if present
  PRODUCES  files it writes
  run(run, cfg) -> small dict summary (logged to run_log.json)
and optionally:
  default(run, cfg)  writes a stand-in output when the stage is removed from config 'steps'
"""
from . import (s01_sample, s02_scenes, s03_quality, s04_detect, s05_track, s06_protagonist,
               s07_visibility, s08_select, s09_export, s10_report, s11_tag)

ORDER = [s01_sample, s02_scenes, s03_quality, s04_detect, s05_track, s06_protagonist,
         s07_visibility, s08_select, s09_export, s11_tag, s10_report]
BY_NAME = {m.NAME: m for m in ORDER}
