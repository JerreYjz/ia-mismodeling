# bash run.sh <script.py> [args]: a script of this folder in the cocoa environment
bash "$(dirname "$0")/../cut_validation/gbias_ia_test/cocoa_python.sh" "$(cd "$(dirname "$0")" && pwd)/$1" "${@:2}"
