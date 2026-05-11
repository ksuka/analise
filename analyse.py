file_path = 'C:\Users\ksika\Downloads\Толстой Лев. Детство - royallib.com.txt'

import re
import matplotlib.pyplot as plt
from collections import Counter
from itertools import zip_longest
import numpy as np


with open(file_path, 'r', encoding='utf-8') as f:
    for line in f:
