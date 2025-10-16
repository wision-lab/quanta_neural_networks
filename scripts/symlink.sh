while getopts d: flag
do
    case "${flag}" in
        d) dir=${OPTARG};;
        *) dir="/nobackup2/vsundar4";;
    esac
done

# dir refers to directory containing the folder quanta_vision
# For oldfashioned this is /nobackup2/vsundar4/
# For pinksquirrel this is /nobackup2/vsundar4/

ln -sfn ${dir}/quanta_vision/sequences data/sequences
ln -sfn ${dir}/quanta_vision/sequences/masks/hot_pixel_mask data/hot_pixel_mask
ln -sfn ${dir}/quanta_vision/sequences/masks/dead_pixel_mask data/dead_pixel_mask
ln -sfn ${dir}/quanta_vision/sequences/masks/color_filter_array data/color_filter_array
