#!/bin/bash
# cair server (no sudo): run a command with the old absolute paths (/mnt/storage/puneeth, /home/spl-domain)
# bind-mounted onto the copy under ~/Desktop/rahul/projects. Replaces the two `sudo ln -s` lines of
# RESUME_ON_NEW_SERVER.md §1.   Usage: bash on_cair.sh <command ...>     e.g. bash on_cair.sh bash run_unattended_5.sh
P=/home/cair-domain/Desktop/rahul/projects
exec bwrap --dev-bind / / \
  --tmpfs /mnt  --bind $P/puneeth /mnt/storage/puneeth \
  --tmpfs /home --bind /home/cair-domain /home/cair-domain --bind $P/spl-domain /home/spl-domain \
  -- "$@"
