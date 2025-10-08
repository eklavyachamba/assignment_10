#Name- Eklavya Chauhan
#Roll no- 2311067
#Question 1
import math
from mylib import MidpointMethod, TrapezoidalMethod

# Define the functions
def f1(x):
    return 1 / x

def f2(x):
    return x * math.cos(x)

def f3(x):
    return x * math.atan(x)

# Analytical results
exact_values = {
    "I1": 0.69314718,                  # ln(2)
    "I2": (math.pi / 2) - 1,           # π/2 - 1
    "I3": (math.pi / 4) - 0.5          # π/4 - 1/2
}

# Integration ranges
integrals = [
    ("I1", f1, 1, 2),
    ("I2", f2, 0, math.pi / 2),
    ("I3", f3, 0, 1)
]

# N values
N_values = [4, 8, 15, 20]

# Output files
outfile_summary = "Results.txt"
outfile_detail = "integration_details.txt"

# Clear old content
open(outfile_summary, "w").close()
open(outfile_detail, "w").close()

# Print & write table header
header_line = (
    f"{'Integral':<6}{'N':<6}{'Midpoint':<15}{'Trapezoidal':<15}"
    f"{'Analytical':<15}{'Error(Mid)':<15}{'Error(Trap)':<15}\n"
    + "-" * 90 + "\n"
)
print(header_line, end="")

with open(outfile_summary, "a") as f:
    f.write("NUMERICAL INTEGRATION SUMMARY (Midpoint & Trapezoidal)\n")
    f.write(header_line)

# Perform all integrations
for name, func, a, b in integrals:
    for N in N_values:
        # Midpoint Method- details in integration_details.txt
        mid = MidpointMethod(func, a, b, N, outfile_detail)
        mid_result = mid.integrate()

        # Trapezoidal Method- details in integration_details.txt
        trap = TrapezoidalMethod(func, a, b, N, outfile_detail)
        trap_result = trap.integrate()

        # Analytical value and errors
        exact = exact_values[name]
        err_mid = abs(exact - mid_result)
        err_trap = abs(exact - trap_result)

        # Prepare table line
        line = (
            f"{name:<6}{N:<6}{mid_result:<15.8f}{trap_result:<15.8f}"
            f"{exact:<15.8f}{err_mid:<15.8e}{err_trap:<15.8e}\n"
        )

        # Print to console
        print(line, end="")

        # Append to summary file
        with open(outfile_summary, "a") as f:
            f.write(line)

# Footer
footer = "\nDetailed stepwise results are saved in integration_details.txt\n"
print(footer)
with open(outfile_summary, "a") as f:
    f.write(footer)

print(f"Summary saved in: {outfile_summary}")
print(f"Detailed calculations saved in: {outfile_detail}")