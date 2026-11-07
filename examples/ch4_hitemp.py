"""User-run CH4 example; 4250..4251 cm^-1 inclusive, 296 K, 1 atm."""
from hitemp_quickstart import main

if __name__ == "__main__":
    main("CH4", 6, 4250., 4251.01, temperature_k=296., mole_fraction=.01, path_length_cm=100.)
