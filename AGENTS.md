NEVER CREATE REDUNDANT md file unless I clearly specify.

NOT Run ANY TEST SCRIT unless I clearly specify, since the environment is wsl conda, 
    so might need to run `wsl` then `conda activate base` to run the script. 

If the current environment is wsl, when run the test, always include the 
    current project directory in the PYTHONPATH, so that it can import the local package. 
