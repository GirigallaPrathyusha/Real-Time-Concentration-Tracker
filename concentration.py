import sys

try:
    import concen_tracker
except Exception as error:
    print("Failed to start concentration tracker:", error)
    sys.exit(1)

if __name__ == '__main__':
    # `concen_tracker` executes its main loop on import; nothing else required here.
    pass

