This is a demonstration in a made world, not evidence about people.

# V37 · Resuming after a status write conflict

The A2 pilot completed its 31st original and replay before Windows denied replacement of the local status file. The last published counter was 30. The [receipt check](../../../results/v37/CONTINUATION_IO.json) links the attempted write, its predecessor and the 31 verified pairs. The old status, log, admission and pending write are retained separately. There is no evidence that a scientific check failed. The exact cause of the access denial is unknown.

Keep the existing registration, stage admissions, choices, attempt paths, replay and analysis code. A separate operations entry point retries only transient replacement errors, preserves the data being written and avoids opening active status files during ordinary scheduling. At handover, wait for the active child to exit before pausing new admissions. Acquire the same exclusive locks only after the previous controller exits. Never start a second dispatcher. An operator stop always takes priority. Validate the retained A2 receipt prefix before resuming. A new invocation first verifies previously completed pairs and continues at the next missing one. The 10.78125 CPU seconds for the checked prefix already enter the final sum. Do not add them twice.

The [continuation](CONTINUATION.md) runs by dependency. A completed comparison, a failed instrument and an execution fault have different dispositions. A worker with a failed comparison control cannot certify a dependent. No human conclusions follow from any of these checks.
