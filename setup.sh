#!/bin/bash
# One-time setup for this repository
chmod 755 .githooks/*
git config core.hooksPath .githooks
echo "Git hooks configured."

