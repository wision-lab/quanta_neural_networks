#!/bin/zsh
echo "Uploading code to oldfashioned"
rsync --delete-after \
--filter=":e- .gitignore" --filter "- .git/" --filter "- outputs/" \
--exclude="weights/" \
--include="conf/data" \
--filter "- logs/" --filter "- data/" \
-vaP --links \
. vsundar4@pinksquirrel.cs.wisc.edu:/nobackup/vsundar4/quanta_neural_networks

echo "Downloading outputs from oldfashioned"
rsync -vaP --update \
--filter="- *.pth" \
--filter="- */tensorboard/**" \
vsundar4@pinksquirrel.cs.wisc.edu:/nobackup/vsundar4/quanta_neural_networks/outputs/ outputs/
