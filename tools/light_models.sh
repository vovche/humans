#!/bin/sh
# Rebuild every ready-made light model from the full ones: sh tools/light_models.sh
set -e
cd "$(dirname "$0")/.."
RIDES=mount,dismount,ride_wait,bike_ride,scooter_start,scooter_stop,scooter_ride,ladder_climb,eat_bite,eat_bowl,drink,sit_bench,sit_eat,lie_bunk,rub_wrists,swim_idle,swim,swim_fast,fall_back,fall_front,get_up_back,get_up_front
for c in man woman girl boy; do
  r=$RIDES
  case $c in man | woman) r=$r,moto_ride ;; esac # the motorcycle is for adults
  python3 simplify.py $c --tris 6000 --rig full --fps 30 -o models/human_${c}_mid.glb
  python3 simplify.py $c --tris 2500 --rig humanoid --fps 24 -o models/human_${c}_low.glb \
    --clips idle,walk,run,jumping_jacks,wave,dance_salsa,dance_chicken,clap,cheer,talk,six_seven,$r
  python3 simplify.py $c --tris 1500 --rig simple --fps 15 -o models/human_${c}_crowd.glb \
    --clips idle,walk,run,jumping_jacks,wave,wave_both,dance_chicken,clap,cheer,talk,six_seven
done
