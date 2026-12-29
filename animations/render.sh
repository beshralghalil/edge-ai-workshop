#!/usr/bin/env bash
# Render all workshop animations from scratch.
#   ./render.sh            -> everything
#   ./render.sh a05 a08    -> only rows whose scene file starts with these prefixes
# Loops  -> videos/<NAME>.mp4 (seamless, caption-free) + posters/<NAME>.png (still for PDFs / no-video fallback)
# Stills -> figures/<NAME>.png
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
if [[ ! -x $PY ]]; then
  uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python manim
fi
mkdir -p videos posters figures

# file                      scene class            output name                poster: seconds | end | still
CLIPS=(
  "a00_room_monitor         A00RoomMonitor         A00_room_monitor           end"
  "a00_room_monitor         A00SystemChain         A00_system_chain           still"
  "a00_room_monitor         A00Progress1             A00_progress_P1_cpu_fp32         end"
  "a00_room_monitor         A00Progress2             A00_progress_P3_npu_fp16         end"
  "a00_room_monitor         A00Progress3             A00_progress_P4_npu_int8         end"
  "a00_room_monitor         A00Progress4             A00_progress_P6_rga_zero_copy    end"
  "a00_room_monitor         A00Progress5             A00_progress_P7_fast_post        end"
  "a00_room_monitor         A00Progress6             A00_progress_P8_threads          end"
  "a01_conv_macs            A01aConvSliding        A01a_conv_sliding          end"
  "a01_conv_macs            A01bMacCount           A01b_mac_count             end"
  "a01_conv_macs            A01cThreeProcessors    A01c_three_processors      end"
  "a02_memory_roofline      A02aSharedBus          A02a_shared_bus            end"
  "a02_memory_roofline      A02bRoofline           A02b_roofline              end"
  "a03_latency_throughput   A03aSequential         A03a_sequential            end"
  "a03_latency_throughput   A03bPipelined          A03b_pipelined             end"
  "a03_latency_throughput   A03cBottleneck         A03c_bottleneck            end"
  "a03_latency_throughput   A03dFpsVsLatency       A03d_fps_vs_latency        end"
  "a03_latency_throughput   A03eTimeBudget         A03e_time_budget           end"
  "a04_rknn_compiler        A04aFuse               A04a_fuse                  end"
  "a04_rknn_compiler        A04bFoldConstants      A04b_fold_constants        end"
  "a04_rknn_compiler        A04cTiling             A04c_tiling                end"
  "a04_rknn_compiler        A04OneOnnxManyRknn     A04_one_onnx_many_rknn     still"
  "a05_affine_quant         A05aQuantRuler         A05a_quant_ruler           end"
  "a05_affine_quant         A05bOutlier            A05b_outlier               end"
  "a05_affine_quant         A05NumberFormats       A05_number_formats         still"
  "a06_rounding_vs_clipping A06aRangeChoice        A06a_range_choice          end"
  "a06_rounding_vs_clipping A06ErrorCurve          A06_error_curve            still"
  "a07_light_to_pixels      A07aBayerDemosaic      A07a_bayer_demosaic        end"
  "a07_light_to_pixels      A07bIspChain           A07b_isp_chain             end"
  "a07_light_to_pixels      A07Nv12VsRgb           A07_nv12_vs_rgb            still"
  "a08_letterbox            A08aLetterbox          A08a_letterbox             end"
  "a08_letterbox            A08bUnletterbox        A08b_unletterbox           end"
  "a08_letterbox            A08StretchWrong        A08_stretch_wrong          still"
  "a09_yolo_grid_dfl        A09aGrids              A09a_grids                 end"
  "a09_yolo_grid_dfl        A09bDflBox             A09b_dfl_box               end"
  "a09_yolo_grid_dfl        A09cCandidates         A09c_candidates            end"
  "a10_nms                  A10aNms                A10a_nms                   end"
  "a10_nms                  A10Crowd               A10_crowd                  still"
  "a11_pipeline_queues      A11aUnboundedQueue     A11a_unbounded_queue       end"
  "a11_pipeline_queues      A11bDropOldest         A11b_drop_oldest           end"
  "a12_ab_update            A12aUpdateCommit       A12a_update_commit         end"
  "a12_ab_update            A12bUpdateRollback     A12b_update_rollback       end"
  "a13_model_as_data        A13aPytorchToOnnx      A13a_pytorch_to_onnx       end"
  "a14_the_board            A14aChipTour           A14a_chip_tour             end"
  "a14_the_board            A14bSoftwareStack      A14b_software_stack        end"
  "a14_the_board            A14VersionTriangle     A14_version_triangle       still"
  "a15_operators            A15aCpuFallback        A15a_cpu_fallback          end"
  "a16_npu_cores            A16aOneModelThreeCores A16a_one_model_three_cores end"
  "a16_npu_cores            A16bThreeModels        A16b_three_models          end"
  "a17_buffers              A17aDriverQueue        A17a_driver_queue          end"
  "a17_buffers              A17bManyCopies         A17b_many_copies           end"
  "a17_buffers              A17cZeroCopy           A17c_zero_copy             end"
  "a17_buffers              A17dOverwritten        A17d_overwritten           end"
  "a18_staying_alive        A18aWatchdog           A18a_watchdog              end"
  "a18_staying_alive        A19aHalving            A19a_halving               end"
  "a20_regions              A20Regions             A20_regions                still"
  "a21_vision               A21Heads               A21_heads                  still"
  "a21_vision               A21TrackingLoop        A21_tracking_loop          still"
  "a21_vision               A21DataLoop            A21_data_loop              still"
)

for row in "${CLIPS[@]}"; do
  read -r file scene name poster_t <<<"$row"
  if [[ $# -gt 0 ]]; then
    keep=0; for p in "$@"; do [[ $file == $p* ]] && keep=1; done
    [[ $keep == 1 ]] || continue
  fi
  echo "== $name"
  if [[ $poster_t == still ]]; then
    (cd scenes && "../$PY" -m manim render -s -r 1280,720 --media_dir ../media \
        --disable_caching --progress_bar none -v WARNING "$file.py" "$scene")
    cp "$(ls -t media/images/$file/$scene*.png | head -1)" "figures/$name.png"
    continue
  fi
  (cd scenes && "../$PY" -m manim render -r 1280,720 --fps 30 --media_dir ../media \
      --disable_caching --progress_bar none -v WARNING "$file.py" "$scene")
  cp "media/videos/$file/720p30/$scene.mp4" "videos/$name.mp4"
  if [[ $poster_t == end ]]; then   # final state, just before the loop fades back (LoopScene.HOLD_END)
    poster_t=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "videos/$name.mp4" | awk '{print $1 - 1.3}')
  fi
  ffmpeg -v error -y -ss "$poster_t" -i "videos/$name.mp4" -frames:v 1 "posters/$name.png"
done
echo "done: $(ls videos | wc -l) videos, $(ls figures | wc -l) figures"
