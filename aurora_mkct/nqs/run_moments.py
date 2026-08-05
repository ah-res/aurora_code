from aurora_mkct.nqs._base_moments import run_moments as _run_moments
import sys

def run_moments(*args, **kwargs):
    """Run moments calculation.
    
    Can be called from Jupyter or from command line.
    """
    return _run_moments(*args, **kwargs)

if __name__ == "__main__":
    in_jupyter = 'ipykernel' in sys.modules or 'jupyter' in sys.modules
    if in_jupyter:
        original_argv = sys.argv
        try:
            sys.argv = [original_argv[0]] if original_argv else ['']
            run_moments()
        finally:
            sys.argv = original_argv
    else:
        run_moments()