# FNAF live control for Steam Remote Play

Extract this directory inside the existing Lumine2 client folder, alongside run.py. Targets LumineResearch/Lumine2 commit 5c02a77, installed Windows client with client/.venv. No edits to upstream files. This is a launcher, not a standalone inference engine. Keep the existing SSH tunnel open from 127.0.0.1:18000 to the Lumine2-EN SASH server on 127.0.0.1:8000. Use a dedicated session because each start resets server history. No GPU provisioning or SSH startup is performed.

Open Security Breach on the Deck and stream it to Steam on Windows. Use ordinary user permissions. Enable keyboard/mouse forwarding and verify that physical WASD and mouse work in the stream. Put the game on the primary monitor, turn off Caps Lock, dismiss overlays and load gameplay. The remote server receives game images. Keep private notifications off and the window unobstructed. In-game and Steam overlays sharing the same window cannot be detected by the focus check.

From the Windows client directory in PowerShell run

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\live_fnaf\Start-FNAF.ps1

For another screen append -MonitorIndex 2 if appropriate. When prompted, switch to the game within 6 seconds. Return to the console and check the printed title. Type FNAF only for the correct window. Switch back to gameplay. F8 starts or pauses. Wait for the launcher to report that the previous arm has drained before pressing F8 again. Each resume checks pinned SASH health and starts a fresh model context. A busy or unreachable endpoint waits at most about 10 seconds (bounded by the existing session deadline); no new inputs are sent during the wait. F9 and focus-loss release inputs without waiting for a model request. Do not start a second launcher on the same server. F9 stops the launcher. Control also stops on focus loss. The 120 s deadline starts with the first F8 and includes pauses. Hotkeys act on Windows, not the Deck. Stopping input does not pause FNAF or stop RunPod. Pause the game manually and stop GPU billing separately. Avoid killing the Python process while keys are held.

The existing client handles window capture (1024x576 maximum), model requests, six-slice actions and logs under execution_data. The wrapper filters gameplay keys, tracks held keys/buttons, checks the selected window and process, and gates motion and clicks. Aim and forwarding depend on Steam settings. It cannot recognize a menu within the game. Stop with F9 before opening menus. If the steam window is recreated, relaunch. The GPU server may finish an in-flight request after stop.

For optional offline checks from the installed client folder use

    .\.venv\Scripts\python.exe .\live_fnaf\test_live.py

Each launcher invocation makes a uniquely named local directory `execution_data/fnaf-<id>/`. It contains the metadata-only `events.jsonl` journal (arm/pause/stop/drain events), separate `arm-NNN.jsonl` upstream step logs, and per-arm `.server.jsonl` configuration sidecars. Keep the step logs private: they may contain screenshots and model text. The journal cannot establish gameplay success.

## Changing the task during a run

Pass a text file, and the launcher sends its contents as the task. Edits apply with the next frame, without stopping the loop or releasing the game:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\live_fnaf\Start-FNAF.ps1 -InstructionFile .\task.txt

A navigator in the same process can call `LiveInstruction.set(text)` instead (`live_instruction.py`).

- **Each change erases the model's memory.** SASH at the pinned revision starts a fresh context when the system prompt changes. Change the task at a new landmark, not every few seconds, and put what the model must know into the text. Whitespace-only edits are ignored.
- Write a temporary file and replace the real one (`os.replace`), so a half-written task is never read. A missing, empty, non-UTF-8 or over-long (2000 characters) file keeps the current task.
- If the file already exists at startup, it replaces the default task. Delete an old one first.
- A request already in flight finishes with the old task.
- Step logs: `live_instruction` and `live_instruction_revision` are what was sent. The upstream `instruction` field keeps the task the arm started with. `events.jsonl` records `instruction_changed` and `instruction_applied` (the first answered request) without the text.

Checked against the pinned client with a fake server and a fake game. The delay of the first answer after a change and the effect on play are not measured: that needs a GPU.
