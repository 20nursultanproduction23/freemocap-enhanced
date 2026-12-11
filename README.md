# FreeMoCap Enhanced: multi-actor capture for game cutscenes

An add-on for [FreeMoCap](https://freemocap.org/) 1.8.x. It records **2–4 actors at once** with ordinary cameras and turns the take into finished cutscene material: one clean skeleton per actor, Blender and Unity exports, weapons and props, hit markers, a camera plan, and facial animation from a phone.

FreeMoCap stays as it is. The add-on starts it with an extra panel and works on its standard recording folders: `synchronized_videos/` and `*_camera_calibration.toml`.

> **A note from the author.** Let me be honest: last time I put a raw, half-working version here, and I'm sorry for that. I've rebuilt it since. This time it should work. But I still don't have a multi-camera setup to check it on a real shoot of my own. It was checked on recorded data instead: CMU Panoptic real multi-camera video with its 3D ground truth (numbers below), plus synthetic tests. I would really value your feedback. If you try it on your recordings and something breaks, please open an issue. I'll fix it.

---

## Checked against ground truth

Data: **CMU Panoptic Studio**, sequence `170221_haggling_b1`, **4 HD cameras only** (out of 31), 45 s, three people who walk in one after another.

The camera calibration was converted to a FreeMoCap toml. The take was processed as an ordinary recording, and the result was compared with Panoptic `hdPose3d` (coco19 joints) frame by frame.

| | all frames | while all three are in the room |
|---|---|---|
| people found | 82.6 % | **98.0 %** |
| detections in the empty room | 0 | — |
| identity switches | **0** | **0** |
| mean joint error | 8.0 cm | **6.8 cm** (median 5.8 cm) |

Every missed person was someone walking in, before the 4 cameras could see them.

Per joint, while all three are in the room (left / right):

| nose | shoulders | elbows | wrists | hips | knees | ankles |
|---|---|---|---|---|---|---|
| 1.8 | 2.6 / 2.9 | 4.0 / 10.0 | 4.6 / 8.9 | 5.5 / 4.3 | 6.4 / 3.0 | 10.5 / 15.6 cm |

The scripts are in `verification/`, so anyone can repeat the check:
- `panoptic_to_freemocap.py` converts the calibration;
- `panoptic_compare.py` matches actors to ground-truth people and reports misses, false detections, identity switches and per-joint errors.

The Panoptic data is not included. Download it from CMU under their own terms (non-commercial research).

---

## What it adds

### Capture
- **Several actors in one take.** Whole-body 2D detection (RTMPose, 133 points per person, via `rtmlib`), cross-view matching with epipolar geometry and the Hungarian algorithm, per-actor triangulation. Output is in FreeMoCap's own 553-point layout, so every actor gets a normal FreeMoCap `output_data/` folder.
- **Stable identities.**
  - Tracks are cut at implausible jumps and at gaps in reliable frames, then stitched back by position and motion.
  - Optional ArUco chest badges (IDs 40–43) pin "Actor 1", "Actor 2"… for the whole take.
- **Who is in the room.** Every actor has presence spans. People who walk in or out are not "held" in the last pose. Nothing is reported in an empty room.
- **Camera sync check.** Estimates sub-frame offsets between cameras from motion. Frame timestamps or a flash are used when available.
- **Coverage planner** (`coverage_check.py`): from the calibration, shows where on the floor each actor is seen by enough cameras.
- **Live skeleton** while recording, inside FreeMoCap. Detection runs in a separate process, so the GUI does not freeze.
- **Dark cameras fixed:** if FreeMoCap’s fixed exposure gives an almost black picture (common with laptop webcams), auto exposure is switched on when the camera connects.

### Cleanup
- Bone lengths kept constant per actor (FK, with medians from reliable frames only).
- Jitter filter (OneEuro + Butterworth) and an RTS smoother.
- Floor detection: one shared scene frame for all actors, Blender and Unity.
- **Legs.** Detected ankles stuck to the image edge are rejected and rebuilt from the knee with a standing prior. Foot contacts and sliding are fixed. Toes stay on the floor while planted.
- Fingers: hand shape kept between frames, and the wrists of body and hand are joined.
- Contacts between actors (hand on shoulder, grabs) are kept instead of being pushed apart.
- Occlusion, outlier frame and detector drift checks.

### Props and fights
- **Props with ArUco markers** (5×5 dictionary, so they never clash with FreeMoCap's 4×4 board). Each prop gets a 6-DoF track and a holder, and it is followed by the hand while the marker is hidden.
- **Hits:** frame, attacker, victim, weapon or limb, body part, speed → `hits.json`.

### Review and edit: the take viewer
- 3D view of all actors next to the camera videos, with a timeline.
- Fix identity swaps by hand and trim the take. Edits go to `edits.json` and are re-applied without re-running detection.
- Cut named clips for the game (idle, walk, attack…), looped or one-shot.
- Preview on a real character: a rigged FBX hero is fitted to the skeleton in Blender and shown in the viewer.
- Take audio: recorded with the take or attached afterwards, and lined up to the video.
- Face strip: the actor's facial channels under the timeline, and a 3D test head.

### Face from a phone
- Facial capture (52 ARKit blendshapes) from a phone or webcam session is attached to the right actor. Sync uses the shared clock or the take timestamps.
- A calm 2-second start becomes the neutral face, and its offset is subtracted.
- Weak channels are rescaled: MediaPipe blink and jaw values often peak at 0.2–0.4 and are brought to the full range.
- **Lips from the voice** when there is no face video, or to fill gaps. The camera plan knows who is speaking.

### Export
- **Blender:** every actor through the FreeMoCap Blender add-on, plus one `all_actors.blend`.
- **Unity:** Humanoid FBX per actor (Mixamo bone names, T-pose rest), props FBX, `hits.json`, `shots.json`, `clips.json`, `presence.json`, `face_actor_N.json`.

### Unity tools (`unity/MocapTools`)
- **Importer:** Humanoid set up automatically, no compression, jaw, clips split from `clips.json`.
- **Tools → Мокап → Собрать кат-сцену** (Build cutscene): one Timeline per take.
  - Hero tracks; weapons in the hand; audio; "Hit" signals.
  - Actors are shown only while they are in the room.
  - A cutscene camera with planned shots: wide, two-shot, over-the-shoulder, close-up on the speaker, push-in on a hit. Shots can be edited in the Inspector.
- **MocapFace:**
  - drives ARKit-named blendshapes on any character;
  - turns separate eye bones;
  - three blink modes: eyelid bone, squash the eye, or swap the eye picture (for drawn eyes).
- **MocapBladeGuard:** two weapons in the hands don't pass through each other.

---

## Install

1. Install FreeMoCap 1.8.x into a Python 3.11 environment.
2. In the same environment, install the rest:

   ```
   pip install -r requirements.txt
   ```

   Pick one ONNX runtime: `onnxruntime-directml` (any GPU on Windows), `onnxruntime-gpu` (NVIDIA) or `onnxruntime` (CPU).
3. Install [Blender](https://www.blender.org) (free). It is needed for the Blender and Unity export and the hero preview. It is found automatically; if not, the app asks you to point to `blender.exe` once and remembers it (or set `BLENDER`).
4. For the face, also install [Face Capture](https://github.com/20nursultanproduction23/face_capture) anywhere. The add-on finds its recordings by itself after you start Face Capture once.

## How to use

The same guide opens in the app: the **How to use** button in the FreeMoCap welcome window and in the Actors panel (English and Russian).

### 1. Setup (once per camera layout)
- **Cameras:** at least 2, better 3–4, around the stage at chest to head height, so every actor is seen by at least two cameras. **Check camera placement** in the Actors panel shows on a floor plan where actors are seen well and where the blind spots are.
- **Calibration:** the normal FreeMoCap calibration with the pattern board. Re-calibrate after moving any camera.
- **Light:** even, no dark corners. If a camera gives an almost black picture, the add-on switches it to auto exposure by itself.

### 2. Recording
1. New session → choose how many actors are in the frame.
2. A live skeleton is drawn over the cameras, with a red warning when someone is not seen.
3. Optional:
   - chest badges (ArUco 40–43), so "Actor 1" is always the same person;
   - markers on weapons and props (**Prop markers**);
   - sound (**Record audio**), with one clap at the start;
   - face: [Face Capture](https://github.com/20nursultanproduction23/face_capture) on the same computer. Start its recording **before** FreeMoCap and stop it **after**.
4. Record the take as usual.

### 3. Processing (automatic)
After FreeMoCap finishes, the take goes to the **Actors** tab and processing starts by itself. You can also pick a recording folder and press **Process**.

The add-on then, by itself:
- finds people on every frame of every camera (133 points per person) and builds each actor in 3D;
- keeps identities through crossings, entries and exits;
- lines the cameras up in time;
- cleans the motion: bones, feet, fingers, contacts;
- finds props and hits;
- attaches the face by time (Face Capture tells the add-on where it saves, so its folder can be anywhere; `<take>/face` and `FACE_CAPTURE_RECORDINGS` also work), or moves the lips from the voice;
- plans the cutscene camera.

The panel then reports, per actor, how long they were seen, how well the cameras agree, and any gaps or jumps.

### 4. Review and fix
**Preview and fix** shows 3D next to the camera videos. Here you can:
- swap mixed-up actors;
- trim the take;
- cut game clips;
- preview the motion on your hero;
- check the face strip.

Edits are re-applied without re-detecting.

### 5. Export
- **Build in Blender:** `all_actors.blend`.
- **Export for Unity:** Humanoid FBX per actor, props, hits, shots, face.
- **In Unity:**
  1. Copy `unity/MocapTools` into Assets once, and the take export too.
  2. Open **Tools → Мокап → Собрать кат-сцену** (Build cutscene) and pick a hero per actor.

### Troubleshooting
- **An actor disappears:** fewer than two cameras see them.
- **Actors got mixed up:** fix it in Preview and fix, or use chest badges.
- **A camera hangs on "Connecting…":** it gives no picture. For a phone through Camo, open Camo on the phone and Camo Studio on the PC first.
- **Error details:** in the Log at the bottom of the Actors panel.

## Running

- `run_freemocap_enhanced.bat` (or `python run_freemocap_enhanced.py`) starts FreeMoCap with the actor panel.
- `process_actors.bat` (or `python actor_panel.py [recording]`) opens only the panel for an existing recording.

Command line:

```
python mocap_multi.py <recording> [--actors 3] [--device dml|cuda|cpu]
python blender_multi_actor.py <recording> [--unity-only]
python take_viewer.py <recording>
python coverage_check.py <calibration.toml>
python props.py --print 0 3          # printable prop markers
```

Results go to `<recording>/multi_actor/`.

Optional environment variables:
- `FACE_CAPTURE_RECORDINGS`: folders with face sessions, separated by `;`;
- `MOCAP_HERO_DIR`: start folder for picking a hero FBX;
- `FREEMOCAP_TEST_DATA`: test recordings for the data-based tests.

## Tests

```
pytest tests
```

165 tests run without any data. 4 more run when `FREEMOCAP_TEST_DATA` points to a FreeMoCap test recording.

## Known limits

- Proven on Panoptic with 4 cameras and 3 people. A home studio of webcams has not been measured against ground truth yet.
- Elbows, wrists and ankles are the weakest joints (9–16 cm on one side in the test above).
- A person seen by fewer than 2 cameras is not reconstructed.
- Code comments and most UI text are in Russian. The mode selector inside FreeMoCap has an English version; the rest is to be translated.
- Windows is the only tested platform.

## License

AGPL-3.0, the same as FreeMoCap. See `LICENSE`.
