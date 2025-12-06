"""
Tumor Growth Dynamics: Logistic Model with Treatment Effects
================================================================

Author: [Lisset Salinas]
Email: [salinas.lissie@ciencias.unam.mx]
GitHub: [https://github.com/liswizard/Tumor-Growth-Dynamics-Logistic-Model-with-Treatment-Effects]
License: MIT
Version: 1.0.0
Date: [1 Dec 2025]

Description:
------------
Mathematical modeling of tumor growth dynamics under different treatment regimens
using a modified logistic equation. This model simulates how chemotherapy intensity
affects both the growth rate and carrying capacity of tumors.

Mathematical Model:
-------------------
dN/dt = (r - c)N - (r/K)N²

where:
    N(t): Tumor size (cells) at time t
    r: Intrinsic growth rate (1/month)
    c: Treatment/elimination rate (1/month)
    K: Maximum carrying capacity (cells)

Analytical Solution (for r_eff > 0):
-----------------------------------
N(t) = K_eff / [1 + (K_eff/N₀ - 1)exp(-r_eff t)]
with:
    r_eff = r - c
    K_eff = K(1 - c/r)

Applications:
------------
1. Cancer research and treatment optimization
2. Mathematical biology education
3. Clinical trial simulation
4. Pharmacodynamics modeling

Usage:
------
python tumor_growth_model.py
or
import tumor_growth_model as tgm
tg = tgm.TumorGrowth()
tg.run_simulation()
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, asdict
import warnings

# ============================================================================
# DATA CLASSES FOR TYPE SAFETY
# ============================================================================

@dataclass
class ModelParameters:
    """Container for model parameters."""
    r: float = 0.5           # Growth rate (1/month)
    K: float = 1e9           # Carrying capacity (cells)
    N0: float = 1e6          # Initial tumor size (cells)
    t_max: float = 60.0      # Maximum simulation time (months)
    dt: float = 0.1          # Time step for numerical integration
    n_points: int = 600      # Number of time points
    
    def validate(self):
        """Validate parameter values."""
        if self.r <= 0:
            raise ValueError("Growth rate r must be positive")
        if self.K <= 0:
            raise ValueError("Carrying capacity K must be positive")
        if self.N0 <= 0:
            raise ValueError("Initial size N0 must be positive")
        if self.N0 > self.K:
            warnings.warn("Initial size N0 exceeds carrying capacity K")
        return True

@dataclass
class TreatmentCase:
    """Container for treatment scenario."""
    name: str
    c: float                 # Treatment rate
    color: str = "#1f77b4"   # Plot color
    
    def __post_init__(self):
        if self.c < 0:
            raise ValueError("Treatment rate c cannot be negative")

@dataclass
class SimulationResult:
    """Container for simulation results."""
    case_name: str
    treatment_rate: float
    effective_growth_rate: float
    effective_capacity: float
    time_array: np.ndarray
    tumor_size_array: np.ndarray
    final_size: float

# ============================================================================
# MAIN MODEL CLASS
# ============================================================================

class TumorGrowthModel:
    """
    Main class for tumor growth simulation.
    
    Attributes:
        params (ModelParameters): Model parameters
        treatments (List[TreatmentCase]): Treatment scenarios
        results (Dict[str, SimulationResult]): Simulation results
        output_dir (Path): Output directory for results
    """
    
    # Default color palette (ColorBrewer Set2 + custom)
    DEFAULT_COLORS = [
        '#1f77b4',  # Blue
        '#2ca02c',  # Green
        '#d62728',  # Red
        '#9467bd',  # Purple
        '#8c564b',  # Brown
        '#e377c2',  # Pink
        '#7f7f7f',  # Gray
        '#bcbd22',  # Yellow-green
        '#17becf',  # Cyan
    ]
    
    def __init__(self, 
                 params: Optional[ModelParameters] = None,
                 output_dir: str = "results"):
        """
        Initialize tumor growth model.
        
        Args:
            params: Model parameters (uses defaults if None)
            output_dir: Directory to save results
        """
        self.params = params or ModelParameters()
        self.params.validate()
        
        self.treatments: List[TreatmentCase] = []
        self.results: Dict[str, SimulationResult] = {}
        
        # Create output directory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create timestamp for this run
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print(f"✅ Tumor Growth Model initialized")
        print(f"📁 Results will be saved to: {self.output_dir.absolute()}")
    
    def add_treatment(self, 
                     name: str, 
                     c: float, 
                     color: Optional[str] = None):
        """
        Add a treatment scenario.
        
        Args:
            name: Name/description of treatment
            c: Treatment rate (1/month)
            color: Plot color (hex code)
        """
        if color is None:
            color_idx = len(self.treatments) % len(self.DEFAULT_COLORS)
            color = self.DEFAULT_COLORS[color_idx]
        
        treatment = TreatmentCase(name=name, c=c, color=color)
        self.treatments.append(treatment)
        print(f"➕ Added treatment: {name} (c = {c:.3f})")
    
    def add_default_treatments(self):
        """Add default treatment scenarios."""
        default_cases = [
            ("Sin tratamiento", 0.0),
            ("Tratamiento leve", 0.1),
            ("Tratamiento moderado", 0.2),
            ("Tratamiento intensivo", 0.4),
            ("Tratamiento agresivo", 0.49),
        ]
        
        for name, c in default_cases:
            self.add_treatment(name, c)
    
    def logistic_solution(self, 
                         r_eff: float, 
                         K_eff: float, 
                         t: np.ndarray) -> np.ndarray:
        """
        Analytical solution of logistic equation.
        
        Args:
            r_eff: Effective growth rate
            K_eff: Effective carrying capacity
            t: Time array
            
        Returns:
            Tumor size at each time point
        """
        A = K_eff / self.params.N0 - 1.0
        return K_eff / (1.0 + A * np.exp(-r_eff * t))
    
    def numerical_integration(self, 
                            r_eff: float, 
                            t: np.ndarray) -> np.ndarray:
        """
        Numerical integration using 4th-order Runge-Kutta.
        
        Args:
            r_eff: Effective growth rate
            t: Time array
            
        Returns:
            Tumor size at each time point
        """
        dt = t[1] - t[0]
        N = np.zeros_like(t)
        N_current = self.params.N0
        
        for i, _ in enumerate(t):
            N[i] = max(N_current, 0.0)
            
            # RK4 integration
            k1 = r_eff * N_current - (self.params.r / self.params.K) * N_current**2
            k2 = r_eff * (N_current + 0.5 * dt * k1) - \
                 (self.params.r / self.params.K) * (N_current + 0.5 * dt * k1)**2
            k3 = r_eff * (N_current + 0.5 * dt * k2) - \
                 (self.params.r / self.params.K) * (N_current + 0.5 * dt * k2)**2
            k4 = r_eff * (N_current + dt * k3) - \
                 (self.params.r / self.params.K) * (N_current + dt * k3)**2
            
            N_current = N_current + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        return N
    
    def simulate_case(self, treatment: TreatmentCase) -> SimulationResult:
        """
        Simulate tumor growth for a specific treatment.
        
        Args:
            treatment: Treatment scenario
            
        Returns:
            Simulation result
        """
        # Create time array
        t = np.linspace(0, self.params.t_max, self.params.n_points)
        
        # Calculate effective parameters
        r_eff = self.params.r - treatment.c
        
        if r_eff > 1e-10:  # Positive effective growth
            K_eff = self.params.K * (r_eff / self.params.r)
            N_t = self.logistic_solution(r_eff, K_eff, t)
        else:  # No growth or decline
            K_eff = 0.0
            N_t = self.numerical_integration(r_eff, t)
        
        # Create result object
        result = SimulationResult(
            case_name=treatment.name,
            treatment_rate=treatment.c,
            effective_growth_rate=r_eff,
            effective_capacity=K_eff,
            time_array=t,
            tumor_size_array=N_t,
            final_size=N_t[-1]
        )
        
        return result
    
    def run_simulation(self):
        """Run simulation for all treatment cases."""
        print(f"\n{'='*60}")
        print("🚀 STARTING SIMULATION")
        print(f"{'='*60}")
        
        if not self.treatments:
            print("⚠️ No treatments defined. Adding defaults...")
            self.add_default_treatments()
        
        # Run simulations
        for treatment in self.treatments:
            print(f"\n🔬 Simulating: {treatment.name}")
            result = self.simulate_case(treatment)
            self.results[treatment.name] = result
            
            # Print summary
            status = "CRECIMIENTO" if result.effective_growth_rate > 0 else "REGRESIÓN"
            print(f"   • r_eff = {result.effective_growth_rate:.4f} 1/mes ({status})")
            print(f"   • K_eff = {result.effective_capacity:.2e} células")
            print(f"   • N_final = {result.final_size:.2e} células")
        
        print(f"\n✅ Simulation completed: {len(self.results)} cases")
        
        # Save results
        self.save_results()
    
    def plot_linear(self, save: bool = True, show: bool = True):
        """
        Create linear-scale plot.
        
        Args:
            save: Whether to save the figure
            show: Whether to display the figure
        """
        plt.figure(figsize=(12, 7))
        
        # Plot each result
        for treatment in self.treatments:
            result = self.results[treatment.name]
            plt.plot(result.time_array, result.tumor_size_array,
                    label=treatment.name,
                    color=treatment.color,
                    linewidth=2.5,
                    alpha=0.9)
        
        # Formatting
        plt.ylim(0, 1.05 * self.params.K)
        plt.xlabel("Tiempo (meses)", fontsize=14, fontweight='bold')
        plt.ylabel("Tamaño del tumor N(t) (células)", fontsize=14, fontweight='bold')
        plt.title("Crecimiento Tumoral: Modelo Logístico con Tratamiento", 
                 fontsize=16, fontweight='bold', pad=20)
        
        # Add legend with custom formatting
        legend = plt.legend(fontsize=11, loc='lower right', 
                           framealpha=0.95, fancybox=True)
        legend.get_frame().set_edgecolor('black')
        
        # Add grid
        plt.grid(True, alpha=0.3, linestyle='--')
        
        # Add mathematical equation as annotation
        eq_text = r"$\frac{dN}{dt} = (r-c)N - \frac{r}{K}N^2$"
        plt.annotate(eq_text, xy=(0.02, 0.98), xycoords='axes fraction',
                    fontsize=12, verticalalignment='top',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        plt.tight_layout()
        
        if save:
            filename = self.output_dir / f"tumor_growth_linear_{self.timestamp}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            print(f"💾 Linear plot saved: {filename}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_semilog(self, save: bool = True, show: bool = True):
        """
        Create semilogarithmic plot.
        
        Args:
            save: Whether to save the figure
            show: Whether to display the figure
        """
        plt.figure(figsize=(12, 7))
        
        # Plot each result (avoid log(0))
        for treatment in self.treatments:
            result = self.results[treatment.name]
            N_plot = np.maximum(result.tumor_size_array, 1.0)
            
            plt.semilogy(result.time_array, N_plot,
                        label=treatment.name,
                        color=treatment.color,
                        linewidth=2.5,
                        alpha=0.9)
        
        # Formatting
        plt.xlabel("Tiempo (meses)", fontsize=14, fontweight='bold')
        plt.ylabel("Tamaño del tumor N(t) (escala logarítmica)", 
                  fontsize=14, fontweight='bold')
        plt.title("Crecimiento Tumoral: Escala Semilogarítmica", 
                 fontsize=16, fontweight='bold', pad=20)
        
        # Add legend
        plt.legend(fontsize=11, loc='lower right', 
                  framealpha=0.95, fancybox=True)
        
        # Add grid for both major and minor ticks
        plt.grid(True, which='major', alpha=0.4, linestyle='-')
        plt.grid(True, which='minor', alpha=0.2, linestyle=':')
        
        plt.tight_layout()
        
        if save:
            filename = self.output_dir / f"tumor_growth_semilog_{self.timestamp}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f"💾 Semilog plot saved: {filename}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_comparison(self, save: bool = True, show: bool = True):
        """
        Create comparison plot with both linear and semilog.
        
        Args:
            save: Whether to save the figure
            show: Whether to display the figure
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Linear plot
        for treatment in self.treatments:
            result = self.results[treatment.name]
            ax1.plot(result.time_array, result.tumor_size_array,
                    label=treatment.name,
                    color=treatment.color,
                    linewidth=2)
        
        ax1.set_ylim(0, 1.05 * self.params.K)
        ax1.set_ylabel("N(t) (células)", fontsize=12)
        ax1.set_title("Escala Lineal", fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(fontsize=10, loc='lower right')
        
        # Semilog plot
        for treatment in self.treatments:
            result = self.results[treatment.name]
            N_plot = np.maximum(result.tumor_size_array, 1.0)
            ax2.semilogy(result.time_array, N_plot,
                        label=treatment.name,
                        color=treatment.color,
                        linewidth=2)
        
        ax2.set_xlabel("Tiempo (meses)", fontsize=12)
        ax2.set_ylabel("N(t) (escala log)", fontsize=12)
        ax2.set_title("Escala Semilogarítmica", fontsize=14, fontweight='bold')
        ax2.grid(True, which='both', alpha=0.3, linestyle='--')
        
        # Add main title
        fig.suptitle("Comparación de Escalas: Crecimiento Tumoral", 
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        
        if save:
            filename = self.output_dir / f"comparison_{self.timestamp}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"💾 Comparison plot saved: {filename}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def create_results_table(self) -> pd.DataFrame:
        """
        Create results table.
        
        Returns:
            DataFrame with simulation results
        """
        data = []
        for result in self.results.values():
            data.append({
                "Caso": result.case_name,
                "c (1/mes)": result.treatment_rate,
                "r_eff (1/mes)": round(result.effective_growth_rate, 4),
                "K_eff (células)": f"{result.effective_capacity:.2e}",
                "N₀ (células)": f"{self.params.N0:.2e}",
                "N_final (células)": f"{result.final_size:.2e}",
                "Fracción de K": f"{result.final_size/self.params.K:.2%}",
                "Estado": "Crecimiento" if result.effective_growth_rate > 0 else "Regresión"
            })
        
        return pd.DataFrame(data)
    
    def save_results(self):
        """Save all results to files."""
        print(f"\n💾 GUARDANDO RESULTADOS")
        print(f"{'-'*40}")
        
        # 1. Save parameters
        params_dict = asdict(self.params)
        params_file = self.output_dir / f"parameters_{self.timestamp}.json"
        with open(params_file, 'w') as f:
            json.dump(params_dict, f, indent=2)
        print(f"✓ Parámetros: {params_file}")
        
        # 2. Save results table
        df = self.create_results_table()
        csv_file = self.output_dir / f"results_{self.timestamp}.csv"
        df.to_csv(csv_file, index=False, encoding='utf-8')
        print(f"✓ Tabla CSV: {csv_file}")
        
        # 3. Save summary report
        self.save_summary_report(df)
        
        # 4. Create plots
        self.plot_linear(save=True, show=False)
        self.plot_semilog(save=True, show=False)
        self.plot_comparison(save=True, show=False)
    
    def save_summary_report(self, df: pd.DataFrame):
        """Save a summary report."""
        report_file = self.output_dir / f"summary_{self.timestamp}.txt"
        
        with open(report_file, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("RESUMEN DE SIMULACIÓN - MODELO DE CRECIMIENTO TUMORAL\n")
            f.write("=" * 70 + "\n\n")
            
            f.write("📊 PARÁMETROS DEL MODELO\n")
            f.write("-" * 40 + "\n")
            f.write(f"Tasa de crecimiento (r): {self.params.r} 1/mes\n")
            f.write(f"Capacidad de carga (K): {self.params.K:.2e} células\n")
            f.write(f"Tamaño inicial (N₀): {self.params.N0:.2e} células\n")
            f.write(f"Tiempo máximo (t_max): {self.params.t_max} meses\n")
            f.write(f"Número de tratamientos: {len(self.treatments)}\n\n")
            
            f.write("🔬 RESULTADOS POR CASO\n")
            f.write("-" * 40 + "\n")
            
            for _, row in df.iterrows():
                f.write(f"\nCaso: {row['Caso']}\n")
                f.write(f"  • Tasa de tratamiento (c): {row['c (1/mes)']} 1/mes\n")
                f.write(f"  • Tasa efectiva (r_eff): {row['r_eff (1/mes)']} 1/mes\n")
                f.write(f"  • Capacidad efectiva (K_eff): {row['K_eff (células)']} células\n")
                f.write(f"  • Tamaño final: {row['N_final (células)']} células\n")
                f.write(f"  • Estado: {row['Estado']}\n")
            
            f.write("\n" + "=" * 70 + "\n")
            f.write("ARCHIVOS GENERADOS:\n")
            for file in self.output_dir.glob(f"*_{self.timestamp}.*"):
                f.write(f"• {file.name}\n")
            
            f.write("\n" + "=" * 70 + "\n")
            f.write("FECHA DE SIMULACIÓN: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
            f.write("=" * 70 + "\n")
        
        print(f"✓ Reporte: {report_file}")
    
    def print_summary(self):
        """Print summary to console."""
        print(f"\n{'='*70}")
        print("📋 RESUMEN FINAL")
        print(f"{'='*70}")
        
        print(f"\n📊 Parámetros del modelo:")
        print(f"   • r = {self.params.r} 1/mes")
        print(f"   • K = {self.params.K:.2e} células")
        print(f"   • N₀ = {self.params.N0:.2e} células")
        print(f"   • t_max = {self.params.t_max} meses")
        
        print(f"\n🔬 Resultados:")
        df = self.create_results_table()
        print(df.to_string(index=False))
        
        print(f"\n💾 Archivos guardados en: {self.output_dir.absolute()}")
        print(f"{'='*70}\n")

# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Tumor Growth Model: Logistic dynamics with treatment effects",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tumor_growth_model.py                    # Run with defaults
  python tumor_growth_model.py --r 0.3 --K 2e9    # Custom parameters
  python tumor_growth_model.py --no-plot          # Run without plots
  python tumor_growth_model.py --output my_results  # Custom output directory
        """
    )
    
    # Model parameters
    parser.add_argument("--r", type=float, default=0.5,
                       help="Growth rate (1/month), default: 0.5")
    parser.add_argument("--K", type=float, default=1e9,
                       help="Carrying capacity (cells), default: 1e9")
    parser.add_argument("--N0", type=float, default=1e6,
                       help="Initial tumor size (cells), default: 1e6")
    parser.add_argument("--t_max", type=float, default=60.0,
                       help="Maximum simulation time (months), default: 60")
    
    # Treatment parameters
    parser.add_argument("--treatments", type=str, nargs='+',
                       default=["0.0:No treatment", "0.1:Moderate", "0.4:High"],
                       help="Treatments in format 'rate:name', default: 0.0:No treatment 0.1:Moderate 0.4:High")
    
    # Output options
    parser.add_argument("--output", type=str, default="results",
                       help="Output directory, default: results")
    parser.add_argument("--no-plot", action="store_true",
                       help="Disable interactive plots")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="png",
                       help="Output plot format, default: png")
    
    return parser.parse_args()

def main():
    """Main entry point."""
    args = parse_arguments()
    
    try:
        # Create model instance
        params = ModelParameters(
            r=args.r,
            K=args.K,
            N0=args.N0,
            t_max=args.t_max
        )
        
        model = TumorGrowthModel(params=params, output_dir=args.output)
        
        # Add treatments from command line
        for treatment_str in args.treatments:
            if ":" in treatment_str:
                rate_str, name = treatment_str.split(":", 1)
            else:
                rate_str, name = treatment_str, f"Treatment {treatment_str}"
            
            try:
                rate = float(rate_str)
                model.add_treatment(name=name.strip(), c=rate)
            except ValueError:
                print(f"⚠️ Warning: Invalid treatment format '{treatment_str}', skipping")
        
        # Run simulation
        model.run_simulation()
        
        # Create plots
        if not args.no_plot:
            model.plot_linear(show=True)
            model.plot_semilog(show=True)
            model.plot_comparison(show=True)
        
        # Print summary
        model.print_summary()
        
        print("🎉 ¡Simulación completada exitosamente!")
        print(f"📁 Resultados en: {model.output_dir.absolute()}")
        
    except Exception as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)

# ============================================================================
# MODULE USAGE EXAMPLE
# ============================================================================

def example_usage():
    """Example usage of the TumorGrowthModel class."""
    print("📚 EJEMPLO DE USO DEL MÓDULO")
    print("=" * 50)
    
    # Create model with custom parameters
    params = ModelParameters(
        r=0.8,      # Faster growth
        K=5e8,      # Lower capacity
        N0=1e5,     # Smaller initial tumor
        t_max=36    # 3 years
    )
    
    model = TumorGrowthModel(params=params, output_dir="example_results")
    
    # Add custom treatments
    model.add_treatment("Sin tratamiento", 0.0, "#1f77b4")
    model.add_treatment("Quimioterapia leve", 0.15, "#2ca02c")
    model.add_treatment("Quimioterapia estándar", 0.35, "#d62728")
    model.add_treatment("Terapia combinada", 0.6, "#9467bd")
    
    # Run simulation
    model.run_simulation()
    
    # Generate plots
    model.plot_linear(save=True, show=True)
    
    # Get results table
    df = model.create_results_table()
    print("\n📊 Resultados:")
    print(df.to_string(index=False))
    
    return model

# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
