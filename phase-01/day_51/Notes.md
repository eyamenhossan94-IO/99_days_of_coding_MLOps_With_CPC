# Day-051: Automated Retraining Trigger Policy

## Overview

Models degrade when input distributions drift or real-world performance drops.
A clear retraining policy evaluates drift (PSI), live metric decay, model age,
and minimum cooldown intervals to decide whether retraining should run.
