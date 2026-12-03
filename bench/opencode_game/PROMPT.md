Build a small original browser game called "Tidewarden" in this directory, using plain HTML5 canvas and ES modules, no dependencies and no build step.

Game: the player rotates a lighthouse beam with the mouse (or left/right arrow keys). Boats spawn at the screen edges at night and sail toward the harbour in the centre. Rocks are scattered on the sea. A boat inside the beam sees the rocks and steers around them; a boat outside the beam sails straight and sinks if it touches a rock. Score one point per boat that reaches the harbour; the game ends after five boats sink. Boats spawn faster as the score grows. Show score, boats lost, a start screen and a game-over screen with restart.

You MUST work like this:
1. First write CONTRACT.md: the file list and the exact exported functions, their arguments and the shape of the shared game-state object, so separate authors can work without seeing each other's code. Keep it under 80 lines.
2. Then launch FOUR General subagents IN PARALLEL (all four task tool calls in one single message), each told to read CONTRACT.md first and to write exactly one file:
   - js/state.js   (state creation, constants, spawning of rocks and boats, difficulty)
   - js/update.js  (per-frame simulation: beam angle, boat steering, collisions, scoring, game over)
   - js/render.js  (all canvas drawing: sea, rocks, harbour, lighthouse, beam, boats, HUD, start and game-over screens)
   - js/input.js   (mouse and keyboard handling, start/restart)
   Each file must stay under 200 lines.
3. When all four have finished, write index.html and js/main.js (the game loop) yourself.
4. Verify: run `node --check` on every .js file and fix any errors, and check that every import names a function that the imported file really exports.
5. Finish with a short summary of the files written.
