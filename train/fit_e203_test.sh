#!/usr/bin/env bash
# Fit E203 base members for the official test or a specified historical block.
set -eu

group=${1:?Usage: bash train/fit_e203_test.sh neural|mos [data-dir] [output-dir]}
data=${2:-../data}
output=${3:-outputs/e203-kaggle}
start=2024070200
common=(--data-dir "$data")
direct=direct
wind=wind
if [[ $# -eq 5 ]]; then
    start=$4
    end=$5
    direct=v5-direct-2fold-width80
    wind=v5-wind-2fold
elif [[ $# -le 3 ]]; then
    end=2024080500
    common+=(--official-test)
else
    echo "Pass both historical block boundaries, or neither." >&2
    exit 2
fi
common+=(--block-start "$start" --block-end "$end")
fit() {
    local name=$1
    shift
    if [[ ! -f "$output/$name/$start.npz" ]]; then
        python3 -u -m train.evaluate_v5 "${common[@]}" --output-dir "$output/$name" "$@"
    fi
}
case "$group" in
    neural)
        export PYTORCH_ENABLE_MPS_FALLBACK=1
        fit "$direct" --family direct --inner-folds 2 --direct-wide
        fit "$wind" --family wind --inner-folds 2
        ;;
    mos)
        common+=(--family mos --inner-folds 5 --mos-kernel-spatial-taper --mos-kernel-wind-inputs
                 --mos-kernel-wind-physical --mos-local-wind-advection)
        wrf=(--mos-val-days 5 --mos-kernel-wind-recency --mos-kernel-wind-scales --mos-kernel-partial-whitening)
        gfs=(--mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified --mos-local-quadratic)
        # The two warm-up blocks predate the E168 full-history GFS refit.
        if [[ "$start" > 2024040700 ]]; then gfs+=(--mos-refit-full-history); fi
        fit wrf-thermo "${wrf[@]}"
        fit wrf-wind "${wrf[@]}" --mos-spatial-taper-scale 0.6
        fit gfs-thermo "${gfs[@]}"
        fit gfs-wind "${gfs[@]}" --mos-kernel-partial-whitening --mos-spatial-taper-scale 0.6
        ;;
    *) echo "Expected neural or mos." >&2; exit 2 ;;
esac
