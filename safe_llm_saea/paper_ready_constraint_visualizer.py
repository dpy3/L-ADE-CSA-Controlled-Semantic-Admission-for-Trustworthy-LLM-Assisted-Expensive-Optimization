import os
import math
import numpy as np
import matplotlib.pyplot as plt

def visualize_constraints(problem_name: str, out_dir: str):
    """
    Visualizes the feasible region and constraints for engineering problems.
    Currently supports: 'welded_beam' (2D slice)
    """
    os.makedirs(out_dir, exist_ok=True)
    
    if problem_name == "welded_beam":
        # Welded Beam has 4 vars. We slice on x1(h) and x2(l), fixing x3(t)=8.29, x4(b)=0.205 (near optimum)
        # Or typical bounds: x1,x4 [0.1, 2], x2,x3 [0.1, 10]
        # Let's fix x3=9.0, x4=0.2057 (approx optimum values)
        
        x1_range = np.linspace(0.1, 2.0, 100)
        x2_range = np.linspace(0.1, 10.0, 100)
        X1, X2 = np.meshgrid(x1_range, x2_range)
        
        # Constants
        P = 6000.0; L = 14.0; E = 3.0e7; G = 1.2e7
        tmax = 13600.0; sigmax = 30000.0; deltamax = 0.25
        x3 = 9.0
        x4 = 0.2057
        
        # Vectorized constraints
        # g1: t - tmax <= 0
        # t calculation is complex
        def calc_tau(h, l, t, b):
            M = P * (L + 0.5*l)
            r1 = (l**2) / 4.0
            r2 = ((h + t) / 2.0)**2
            R = np.sqrt(r1 + r2)
            j1 = np.sqrt(2.0) * h * l
            j2 = (l**2) / 12.0
            j3 = ((h + t) / 2.0)**2
            J = 2.0 * (j1 * (j2 + j3))
            t1 = P / (np.sqrt(2.0)*h*l)
            t2 = M * R / J
            tau = np.sqrt(t1**2 + 2.0*t1*t2*(l/(2.0*R)) + t2**2)
            return tau

        Tau = calc_tau(X1, X2, x3, x4)
        G1 = Tau - tmax
        
        # g2: sig - sigmax <= 0
        Sig = 6.0*P*L/(x4*(x3**2)) # Independent of x1, x2 in this formula?
        # Wait, typical welded beam formula: sigma = 6PL / (b * t^2)
        # If x3, x4 are fixed, G2 is constant.
        # Let's check dependency. 
        # Actually g2 usually involves x3, x4. 
        # Let's pick g7: Pc constraint
        # g7: Pc <= P ? No, P - Pc <= 0
        # Pc depends on x3, x4. 
        # g4: x1 - x4 <= 0 -> h <= b ? No, usually h >= b or similar?
        # Standard: g4(x) = x1 - x4 <= 0?
        # Let's just plot G1 (Shear stress) and Objective Cost
        
        # Cost V
        V = 1.10471*(X1**2)*X2 + 0.04811*x3*x4*(14.0 + X2)
        
        plt.figure(figsize=(8, 6), dpi=200)
        cp = plt.contourf(X1, X2, V, levels=20, cmap='viridis', alpha=0.6)
        plt.colorbar(cp, label='Cost')
        
        # Constraint boundaries (G1=0)
        plt.contour(X1, X2, G1, levels=[0], colors='red', linewidths=2, label='Shear Stress Limit')
        
        # g4: x1 - x4 <= 0 => x1 <= x4 (x1 <= 0.2057)
        # plt.axvline(x=x4, color='orange', linestyle='--', linewidth=2, label='Geometry Limit')
        
        plt.xlabel('x1 (h)')
        plt.ylabel('x2 (l)')
        plt.title(f'Welded Beam Landscape (x3={x3}, x4={x4})')
        # plt.legend() # Contour legend is tricky
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "welded_beam_constraint.png"))
        plt.close()

if __name__ == "__main__":
    pass
