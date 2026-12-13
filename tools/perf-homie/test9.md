# Test 9 driving comparisons

The experimental branch starts at LXlarp++ 0.3.0 Beta 1 and integrates Neo Test 9 (4b7f78f).
The normal package profile stays unchanged. Generate a complete local profile with PowerShell 7.

```powershell
tools/perf-homie/test9-profile.ps1 -Profile driving -Output driving.txt
```

With the game closed, back up bin/neo-switches.txt and replace it with the generated file.
Restore your backup to undo the change. Use the same save, route, graphics settings and frame cap.
Keep frame generation off and compare warm runs only. Archive logs/play.log after each run.

| Profile | Change |
| --- | --- |
| base | Beta driving switches and timings on the new binary |
| driving | Adds live pipeline sharing, small texture pools and the optional compute queue |
| compute | Uses five recording workers so the game can issue async compute work. Compare against driving, and check native and fallback batch counts in the log. |
| combined | Adds the Test 9 combined shader profile to driving |
| waves | Adds the eligible wave synchronization changes to combined |
| scatter | Requests GPU scatter uploads on top of driving. Direct uploads can leave few eligible copies. |
| bcpack | Adds experimental packed texture decoding to driving |

The compute queue can remain idle when the title has async compute disabled.
A queue creation message alone does not demonstrate overlap. Check the compute batch counts.
Shader profiles can require a lengthy cache rebuild. Revert on visual defects or hangs.
Pipeline neighbor prewarming is separate. Use pipeline_misses = wait for both sides of that comparison.
