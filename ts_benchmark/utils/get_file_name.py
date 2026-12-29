import os
import socket
import time


def get_unique_file_suffix():
    hostname = socket.gethostname()

    timestamp = int(time.time())

    pid = os.getpid()

    log_filename = f".{timestamp}.{hostname}.{pid}.csv"
    return log_filename
