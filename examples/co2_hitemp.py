"""User-run CO2 example; 2320..2330 cm^-1 inclusive, 900 K, 1 atm."""
from hitemp_quickstart import main

if __name__ == "__main__":
    main("CO2", 2, 2320., 2330.01, temperature_k=900., mole_fraction=.1, path_length_cm=10.)
