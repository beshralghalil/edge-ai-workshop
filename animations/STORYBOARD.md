# Animations

Short, silent, **looping** demonstrations: one idea per clip, a few seconds long, with labels and numbers but no explanatory sentences.
The notebook cell before or after a clip does the explaining. Concepts that don't need motion are still images.

- Render: `./render.sh` (all) or `./render.sh a03 a08` (by scene file prefix). Needs ffmpeg; the script creates `.venv` with Manim Community Edition.
- Output: loops in `videos/` (1280×720, 30 FPS), a poster still of each loop in `posters/` (for PDFs and no-video fallback), still images in `figures/`.
- In a notebook: `video("A03a_sequential")` autoplays and loops muted; `figure("A06_error_curve")` shows a still.
- Code: one scene file per topic in `scenes/`, shared look in `scenes/style.py`. Loops subclass `LoopScene`: the static base is on screen at frame 0 and is restored at the end, so the last frame equals the first. Stills subclass `StillScene`.
- Look: background `#0f1419`, text `#e8edf2`, dim `#8a98a6`, amber `#ffb020` (focus), green `#3ccf8e` (good), red `#ff5d5d` (bad), blue `#4ea1ff` (info). Sans-serif font, no LaTeX.
- Numbers shown in clips are computed in the scene code and checked with `assert`s (MAC counts, quantization errors, IoUs, schedules).

| Session | Name | Kind | Shows |
|---|---|---|---|
| L1 | `A00_room_monitor` | loop | Side view of the treatment room and control room. A staff member walks in (cameras turn red, NOT CLEAR), leaves (CONFIRMING, then CLEAR), the operator starts the beam, someone walks in: beam STOPPED, alarm. |
| L1 | `A00_system_chain` | still | Cameras, then the sensor board (pre, NPU, post, rule), then interlock and console. |
| L1 | `A20_regions` | still | The same drawn ceiling picture twice. Left: the detector's ROI is the room, a screen on the wall is an exclusion zone. Right: the auto exposure uses only the grid cells inside the round lens picture. |
| L1–L9 | `A00_progress_<milestone>` | loop | Same room, beam on, a person walks in at 1.2 m/s. Every milestone is the whole system with one more optimisation; the beam stops after one frame interval + its latency; the floor marker shows how far they got. Top track: all milestones so far, green = ≥ 10 FPS and ≤ 200 ms. Numbers from `media/milestones.json`. |
| L1 | `A01a_conv_sliding` | loop | A 3×3 filter slides over an 8×8 grid; products and sums fill the output; MAC counter. |
| L1 | `A01b_mac_count` | loop | One 3×3, 64→64-channel layer on 80×80 = 236 M MACs; the layers of YOLOv8s add up to ≈ 14.3 G MACs per frame. |
| L1 | `A01c_three_processors` | loop | The same small layer (32 × 32 INT8 multiplications) on one core each: CPU one row per tick, GPU eight, NPU all of it. Red = an instruction. After 32 ticks: 1, 8 and 32 layers. |
| L1, L9 | `A02a_shared_bus` | loop | CPU, GPU, NPU, ISP, VPU, RGA all move data through one DRAM bus until it saturates. |
| L1 | `A02b_roofline` | loop | Roofline: conv under the flat roof, copy-like ops on the slope; doubling TOPS only raises the flat roof. |
| L2 | `A14a_chip_tour` | loop | One camera frame passes ISP, RGA, NPU and CPU to the beam switch; between two blocks it waits in the shared memory. |
| L2 | `A14b_software_stack` | loop | A call goes down from the program through RKNNLite, librknnrt.so and the rknpu driver to the NPU; the result comes back up. |
| L2 | `A14_version_triangle` | still | Compiler, runtime and driver with our versions, and which ones have to fit together. |
| (spare) | `A03a_sequential` | loop | Timing chart, one loop: latency 30 ms, 33 FPS. |
| (spare) | `A03b_pipelined` | loop | Timing chart, stages overlap: latency still 30 ms, 100 FPS. |
| L1 | `A03d_fps_vs_latency` | loop | One walk, three screens: 10 FPS / 100 ms, 10 FPS / 1 s, 2 FPS / 100 ms. A red bar shows how far each one is behind. |
| L1 | `A03e_time_budget` | loop | One step into the room (60 cm, 500 ms), shared by three parts: next picture 100 ms, our answer 200 ms, beam off and reserve 200 ms. |
| (spare) | `A03c_bottleneck` | loop | The NPU stage takes 22 ms: frames wait, 45 FPS, latency 42 → 54 → 66 ms … |
| L3 | `A13a_pytorch_to_onnx` | loop | Left: the `Tiny` code and its `Conv2d` objects holding weight tensors. `torch.onnx.export` steps through `forward`; each line drops out as `Conv`, `Sigmoid`, `Mul` boxes (x feeds Sigmoid and Mul), the weights move beside the Conv boxes. End: the code dims, the graph + weights remain as `tiny.onnx`. |
| L3 | `A15a_cpu_fallback` | loop | Five operators on the NPU: 32 ms. The middle one becomes `Sin` and moves to the CPU: the data leaves the NPU and comes back, 85 ms (measured). |
| L4 | `A04a_fuse` | loop | Conv → BN → SiLU fuse into one NPU op; the DRAM round trips disappear. |
| L3 | `A04b_fold_constants` | loop | A Shape → Gather → Mul branch is computed at compile time and becomes a constant. |
| L4 | `A04c_tiling` | loop | A feature map is cut into tiles that stream through NPU SRAM over 3 cores. |
| L4 | `A04_one_onnx_many_rknn` | still | One ONNX → a different .rknn for each chip (rk3588, rk3576, rv1106). |
| L5 | `A05_number_formats` | still | The bits of FP32, FP16 and INT8: sign, exponent, fraction. |
| L5 | `A05a_quant_ruler` | loop | Float range −1…3 maps onto 256 int8 ticks; 0.5 snaps to a tick and comes back as 0.50196. |
| L5 | `A05b_outlier` | loop | One outlier at 30 stretches the range: ticks 8× apart, 0.5 comes back as 0.48627. |
| L5 | `A06a_range_choice` | loop | Histogram with the int8 ruler: range 0…30 (coarse, rounding error) ↔ clip at 4 (fine, tail clipped). |
| L5 | `A06_error_curve` | still | Total error vs clip threshold: a U curve; the best range sits in between. |
| L6 | `A16a_one_model_three_cores` | loop | Every layer is cut in three; all cores wait for the slowest: 92 ms, 12 images/s (measured, from `milestones.json`). |
| L6 | `A16b_three_models` | loop | Three copies, one per core, nobody waits: 69 ms each, 44 images/s. |
| (spare) | `A07a_bayer_demosaic` | loop | Light → Bayer colour filter → mosaic → demosaic into a dark, blue, noisy RGB image. |
| (spare) | `A07b_isp_chain` | loop | The image passes AE → AWB → denoise → gamma and ends up looking like the world. |
| (spare) | `A07_nv12_vs_rgb` | still | NV12 (Y + half-size UV) = 1.5 bytes/pixel vs RGB = 3 bytes/pixel. |
| L8 | `A08a_letterbox` | loop | 1280×720 → scale 0.5 → 640×360 inside 640×640 with 140 px padding. |
| (spare) | `A08b_unletterbox` | loop | A box in network coordinates: minus padding, divided by scale, lands on the person. |
| (spare) | `A08_stretch_wrong` | still | Stretching to 640×640 instead: squashed people. |
| L10 | `A09a_grids` | loop | The 80×80, 40×40 and 20×20 grids: 8,400 cells. |
| (spare) | `A09b_dfl_box` | loop | One cell: class score, 4 distance histograms, expected values × stride → the box. |
| (spare) | `A09c_candidates` | loop | 8,400 guesses → pre-filter and score threshold → a few candidates per person. |
| L10 | `A10a_nms` | loop | Sort by score, keep the best, delete boxes with IoU > 0.45, repeat: one box per person. |
| (spare) | `A10_crowd` | still | Two people who really overlap (IoU 0.57): NMS at 0.45 deletes one. |
| (spare) | `A11a_unbounded_queue` | loop | Unbounded queue in front of the NPU: FPS stays 25, latency climbs to seconds. |
| (spare) | `A11b_drop_oldest` | loop | One-slot drop-oldest queue: the newest frame replaces the old one, latency stays ≈ 70 ms. |
| (spare) | `A17a_driver_queue` | loop | A camera (67 ms) fills the driver's four buffers, the program (165 ms) takes the oldest: new frames are thrown away, the age of the picture climbs to ≈ 490 ms (measured 482). |
| (spare) | `A17b_many_copies` | loop | The simple preprocessing: NV12 → copy → BGR → floats → small → input. A counter adds up the memory written: 86 MB per picture. |
| (spare) | `A17c_zero_copy` | loop | The frame stays where the ISP wrote it; only the number of the buffer ("fd 7") moves to the RGA, then "fd 9" to the NPU. Copies by the CPU: 0. |
| (spare) | `A17d_overwritten` | loop | One buffer, two threads: picture 2 arrives while the NPU works on picture 1; the box lands on the wrong picture. |
| L12 | `A18a_watchdog` | loop | The program sends signs of life, then hangs; the watchdog locks the beam and restarts it. |
| L12 | `A19a_halving` | loop | Seven stations, the result is wrong: three comparisons with the reference find the station. |
| L12 | `A12a_update_commit` | loop | A/B update: download to B, verify, try once, reboot, health checks pass, commit. |
| L12 | `A12b_update_rollback` | loop | Same, but B fails its health check: watchdog, reboot, the bootloader falls back to A. |
| L10 | `A21_heads` | still | One picture, one shared backbone, four heads: box, pose, role, camera covered. |
| L11 | `A21_tracking_loop` | still | The loop of a tracker: predict, detect, match, update. |
| L13 | `A21_data_loop` | still | The way of the data: collect, clean, label, split, augment, train, test, look at the mistakes, and again. |
