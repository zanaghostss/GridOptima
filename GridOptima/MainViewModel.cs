using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Windows.Input;
using System.Windows.Media;

namespace GridOptima
{
    // ════════════════════════════════════════════════════════════════════
    //  GridOptima — Power Station Placement & Inspection Routing
    //  1) Synthetic map: urban clusters (Gaussian) + rural noise (uniform)
    //  2) Facility location: weighted K-Means (k-means++ init, Lloyd,
    //     multi-restart) — minimizes load-weighted distance to stations
    //  3) Inspection route (TSP):
    //        · Nearest-Neighbor construction (best over all starts)
    //        · 2-Opt local search (delta evaluation)
    //        · EXACT optimum via Held-Karp DP when stations ≤ 13
    //  All algorithms hand-built. Rendering = pure WPF Canvas, no plotting lib.
    // ════════════════════════════════════════════════════════════════════
    public class MainViewModel : INotifyPropertyChanged
    {
        public const double CanvasPx = 620;   // map is drawn into a CanvasPx × CanvasPx square

        private static readonly Color[] Palette =   // tab10
        {
            Color.FromRgb(0x1F,0x77,0xB4), Color.FromRgb(0xFF,0x7F,0x0E),
            Color.FromRgb(0x2C,0xA0,0x2C), Color.FromRgb(0xD6,0x27,0x28),
            Color.FromRgb(0x94,0x67,0xBD), Color.FromRgb(0x8C,0x56,0x4B),
            Color.FromRgb(0xE3,0x77,0xC2), Color.FromRgb(0x7F,0x7F,0x7F),
            Color.FromRgb(0xBC,0xBD,0x22), Color.FromRgb(0x17,0xBE,0xCF),
        };

        public MainViewModel()
        {
            RunCommand = new RelayCommand(RunAll);
            NewSeedCommand = new RelayCommand(() => { Seed = Environment.TickCount % 100000; RunAll(); });
            RunAll();
        }

        // ─────────────── adjustable parameters ───────────────
        private int _seed = 42, _nDemand = 120, _nStations = 8, _urbanCenters = 4,
                    _restarts = 20, _maxIters = 200;
        private double _mapSize = 100, _urbanStd = 6, _urbanSharePct = 66,
                       _loadMin = 1, _loadMax = 10;
        private bool _showAssignLines = true, _useExactTsp = true;

        public int Seed { get => _seed; set { _seed = value; OnPropertyChanged(); } }
        public int NDemand { get => _nDemand; set { _nDemand = value; OnPropertyChanged(); } }
        public int NStations { get => _nStations; set { _nStations = value; OnPropertyChanged(); } }
        public double MapSize { get => _mapSize; set { _mapSize = value; OnPropertyChanged(); } }
        public int UrbanCenters { get => _urbanCenters; set { _urbanCenters = value; OnPropertyChanged(); } }
        public double UrbanStd { get => _urbanStd; set { _urbanStd = value; OnPropertyChanged(); } }
        public double UrbanSharePct { get => _urbanSharePct; set { _urbanSharePct = value; OnPropertyChanged(); } }
        public double LoadMin { get => _loadMin; set { _loadMin = value; OnPropertyChanged(); } }
        public double LoadMax { get => _loadMax; set { _loadMax = value; OnPropertyChanged(); } }
        public int Restarts { get => _restarts; set { _restarts = value; OnPropertyChanged(); } }
        public int MaxIters { get => _maxIters; set { _maxIters = value; OnPropertyChanged(); } }
        public bool ShowAssignLines { get => _showAssignLines; set { _showAssignLines = value; OnPropertyChanged(); RedrawLinesOnly(); } }
        public bool UseExactTsp { get => _useExactTsp; set { _useExactTsp = value; OnPropertyChanged(); } }

        // ─────────────── drawing collections (bound to layered Canvases) ───────────────
        public ObservableCollection<DotVm> DemandDots { get; private set; } = new();
        public ObservableCollection<LineVm> AssignLines { get; private set; } = new();
        public ObservableCollection<StationVm> StationPins { get; private set; } = new();

        private PointCollection _routePoints = new();
        public PointCollection RoutePoints { get => _routePoints; set { _routePoints = value; OnPropertyChanged(); } }

        private string _stats = "";
        public string Stats { get => _stats; set { _stats = value; OnPropertyChanged(); } }

        public ICommand RunCommand { get; }
        public ICommand NewSeedCommand { get; }

        // cached results so toggling the lines checkbox doesn't recompute
        private double[][] _pts = Array.Empty<double[]>();
        private double[] _loads = Array.Empty<double>();
        private double[][] _centers = Array.Empty<double[]>();
        private int[] _labels = Array.Empty<int>();

        // ════════════════════ MAIN PIPELINE ════════════════════
        private void RunAll()
        {
            try
            {
                // sanitize parameters
                int n = Math.Clamp(NDemand, 10, 5000);
                int k = Math.Clamp(NStations, 2, Math.Min(50, n));
                double map = Math.Max(10, MapSize);
                int uc = Math.Clamp(UrbanCenters, 0, 12);
                double share = Math.Clamp(UrbanSharePct, 0, 100);
                double lo = Math.Min(LoadMin, LoadMax), hi = Math.Max(LoadMin, LoadMax);
                int restarts = Math.Clamp(Restarts, 1, 100);
                int iters = Math.Clamp(MaxIters, 10, 1000);

                // 1) synthetic map ------------------------------------------------
                var rng = new Random(Seed);
                (_pts, _loads) = MapGen.Generate(rng, n, map, uc, UrbanStd, share, lo, hi);

                // 2) weighted K-Means facility location ---------------------------
                (_centers, _labels, double inertia, int usedIters) =
                    KMeansW.Fit(_pts, _loads, k, restarts, iters, new Random(Seed));

                double weightedDist = 0;
                for (int i = 0; i < _pts.Length; i++)
                    weightedDist += _loads[i] * Geo.Dist(_pts[i], _centers[_labels[i]]);

                // 3) TSP over the stations ---------------------------------------
                var D = Geo.DistanceMatrix(_centers);
                var nn = Tsp.BestNearestNeighbor(D);
                double nnLen = Tsp.TourLength(nn, D);
                var opt = Tsp.TwoOpt(new List<int>(nn), D);
                double optLen = Tsp.TourLength(opt, D);

                List<int>? exact = null; double exactLen = double.NaN;
                if (UseExactTsp && k <= 13)
                {
                    (exact, exactLen) = Tsp.HeldKarp(D);
                    if (exactLen < optLen - 1e-9) { opt = exact; }   // never show worse than exact
                }

                // 4) draw ----------------------------------------------------------
                Redraw(map, opt);

                // 5) report --------------------------------------------------------
                var sb = new StringBuilder();
                sb.AppendLine("◤ FACILITY LOCATION — weighted K-Means ◢");
                sb.AppendLine($"   demand points: {n}   stations: {k}   restarts: {restarts}");
                sb.AppendLine($"   inertia (Σ w·d²): {inertia:N0}   Lloyd iterations (best run): {usedIters}");
                sb.AppendLine($"   total load-weighted distance: {weightedDist:N1} MW·km");
                sb.AppendLine();
                sb.AppendLine("   Optimal station locations");
                sb.AppendLine($"   {"St.",-5}{"X (km)",9}{"Y (km)",9}{"pts",6}{"load MW",10}");
                for (int s = 0; s < k; s++)
                {
                    int cnt = _labels.Count(l => l == s);
                    double lsum = Enumerable.Range(0, n).Where(i => _labels[i] == s).Sum(i => _loads[i]);
                    sb.AppendLine($"   S{s,-4}{_centers[s][0],9:0.00}{_centers[s][1],9:0.00}{cnt,6}{lsum,10:0.0}");
                }
                sb.AppendLine();
                sb.AppendLine("◤ INSPECTION ROUTE — TSP ◢");
                sb.AppendLine($"   Nearest-Neighbor (best start): {nnLen,9:0.00} km");
                sb.AppendLine($"   2-Opt improved:                {optLen,9:0.00} km   (−{(1 - optLen / nnLen):P1})");
                if (exact is not null)
                {
                    sb.AppendLine($"   EXACT optimum (Held-Karp DP):  {exactLen,9:0.00} km");
                    double gap = optLen / exactLen - 1;
                    sb.AppendLine(gap < 1e-9
                        ? "   → 2-Opt found the certified global optimum. ✔"
                        : $"   → 2-Opt gap vs exact: {gap:P2}");
                }
                else if (UseExactTsp && k > 13)
                    sb.AppendLine("   (exact DP skipped: 2ⁿ states explode above 13 stations)");
                sb.AppendLine($"   visiting order: {string.Join(" → ", opt.Select(i => "S" + i))} → S{opt[0]}");
                Stats = sb.ToString();
            }
            catch (Exception ex) { Stats = "Error: " + ex.Message; }
        }

        // ════════════════════ RENDERING (pure WPF shapes) ════════════════════
        private void Redraw(double map, List<int> tour)
        {
            double scale = CanvasPx / map;
            double SX(double x) => x * scale;
            double SY(double y) => (map - y) * scale;          // flip: math-y up, screen-y down

            var dots = new ObservableCollection<DotVm>();
            for (int i = 0; i < _pts.Length; i++)
            {
                double size = 4 + _loads[i] * 1.4;             // marker size ∝ load
                var col = Palette[_labels[i] % Palette.Length];
                dots.Add(new DotVm
                {
                    Left = SX(_pts[i][0]) - size / 2,
                    Top = SY(_pts[i][1]) - size / 2,
                    Size = size,
                    Fill = new SolidColorBrush(Color.FromArgb(150, col.R, col.G, col.B)),
                    Tip = $"load {_loads[i]:0.0} MW  →  S{_labels[i]}"
                });
            }
            DemandDots = dots; OnPropertyChanged(nameof(DemandDots));

            RedrawLinesOnly(map);

            var pins = new ObservableCollection<StationVm>();
            for (int s = 0; s < _centers.Length; s++)
                pins.Add(new StationVm
                {
                    Left = SX(_centers[s][0]) - 8,
                    Top = SY(_centers[s][1]) - 8,
                    LabelLeft = SX(_centers[s][0]) + 10,
                    LabelTop = SY(_centers[s][1]) - 24,
                    Label = $"S{s} ({_centers[s][0]:0.0}, {_centers[s][1]:0.0})"
                });
            StationPins = pins; OnPropertyChanged(nameof(StationPins));

            var pc = new PointCollection();
            foreach (int idx in tour) pc.Add(new System.Windows.Point(SX(_centers[idx][0]), SY(_centers[idx][1])));
            if (tour.Count > 0) pc.Add(new System.Windows.Point(SX(_centers[tour[0]][0]), SY(_centers[tour[0]][1])));
            RoutePoints = pc;
        }

        private void RedrawLinesOnly(double? mapOverride = null)
        {
            double map = mapOverride ?? Math.Max(10, MapSize);
            double scale = CanvasPx / map;
            var lines = new ObservableCollection<LineVm>();
            if (ShowAssignLines && _pts.Length > 0 && _centers.Length > 0)
                for (int i = 0; i < _pts.Length; i++)
                    lines.Add(new LineVm
                    {
                        X1 = _pts[i][0] * scale,
                        Y1 = (map - _pts[i][1]) * scale,
                        X2 = _centers[_labels[i]][0] * scale,
                        Y2 = (map - _centers[_labels[i]][1]) * scale
                    });
            AssignLines = lines; OnPropertyChanged(nameof(AssignLines));
        }

        public event PropertyChangedEventHandler? PropertyChanged;
        private void OnPropertyChanged([CallerMemberName] string? name = null)
            => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
    }

    // ════════════════ drawable item models ════════════════
    public class DotVm
    {
        public double Left { get; set; }
        public double Top { get; set; }
        public double Size { get; set; }
        public Brush Fill { get; set; } = Brushes.White;
        public string Tip { get; set; } = "";
    }

    public class LineVm
    {
        public double X1 { get; set; }
        public double Y1 { get; set; }
        public double X2 { get; set; }
        public double Y2 { get; set; }
    }

    public class StationVm
    {
        public double Left { get; set; }
        public double Top { get; set; }
        public double LabelLeft { get; set; }
        public double LabelTop { get; set; }
        public string Label { get; set; } = "";
    }

    // ════════════════ map generator ════════════════
    public static class MapGen
    {
        public static (double[][] pts, double[] loads) Generate(
            Random rng, int n, double map, int urbanCenters, double urbanStd,
            double urbanSharePct, double loadMin, double loadMax)
        {
            var pts = new List<double[]>(n);
            int urbanCount = urbanCenters > 0 ? (int)Math.Round(n * urbanSharePct / 100.0) : 0;

            if (urbanCenters > 0 && urbanCount > 0)
            {
                var centers = new double[urbanCenters][];
                for (int c = 0; c < urbanCenters; c++)
                    centers[c] = new[] { Uniform(rng, 0.15 * map, 0.85 * map),
                                         Uniform(rng, 0.15 * map, 0.85 * map) };
                for (int i = 0; i < urbanCount; i++)
                {
                    var c = centers[i % urbanCenters];
                    pts.Add(new[]
                    {
                        Math.Clamp(c[0] + Normal(rng) * urbanStd, 0, map),
                        Math.Clamp(c[1] + Normal(rng) * urbanStd, 0, map)
                    });
                }
            }
            while (pts.Count < n)
                pts.Add(new[] { Uniform(rng, 0, map), Uniform(rng, 0, map) });

            var loads = new double[n];
            for (int i = 0; i < n; i++) loads[i] = Uniform(rng, loadMin, loadMax);
            return (pts.ToArray(), loads);
        }

        private static double Uniform(Random r, double a, double b) => a + r.NextDouble() * (b - a);

        private static double Normal(Random r)   // Box–Muller
        {
            double u1 = 1.0 - r.NextDouble(), u2 = r.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }
    }

    // ════════════════ geometry helpers ════════════════
    public static class Geo
    {
        public static double Dist(double[] a, double[] b)
        {
            double dx = a[0] - b[0], dy = a[1] - b[1];
            return Math.Sqrt(dx * dx + dy * dy);
        }

        public static double[,] DistanceMatrix(double[][] pts)
        {
            int n = pts.Length;
            var D = new double[n, n];
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++)
                    D[i, j] = D[j, i] = Dist(pts[i], pts[j]);
            return D;
        }
    }

    // ════════════════ weighted K-Means (k-means++ · Lloyd · restarts) ════════════════
    public static class KMeansW
    {
        public static (double[][] centers, int[] labels, double inertia, int iters)
            Fit(double[][] pts, double[] w, int k, int restarts, int maxIter, Random rng)
        {
            double bestInertia = double.PositiveInfinity;
            double[][] bestC = Array.Empty<double[]>();
            int[] bestL = Array.Empty<int>();
            int bestIters = 0;

            for (int r = 0; r < restarts; r++)
            {
                var c = InitPlusPlus(pts, w, k, rng);
                var labels = new int[pts.Length];
                int it = 0;
                for (; it < maxIter; it++)
                {
                    bool changed = false;
                    // assignment step
                    for (int i = 0; i < pts.Length; i++)
                    {
                        int arg = 0; double best = double.PositiveInfinity;
                        for (int j = 0; j < k; j++)
                        {
                            double d = Sq(pts[i], c[j]);
                            if (d < best) { best = d; arg = j; }
                        }
                        if (labels[i] != arg) { labels[i] = arg; changed = true; }
                    }
                    // update step: weighted centroid
                    var sumX = new double[k]; var sumY = new double[k]; var sumW = new double[k];
                    for (int i = 0; i < pts.Length; i++)
                    {
                        int l = labels[i];
                        sumX[l] += w[i] * pts[i][0];
                        sumY[l] += w[i] * pts[i][1];
                        sumW[l] += w[i];
                    }
                    for (int j = 0; j < k; j++)
                    {
                        if (sumW[j] > 1e-12)
                            c[j] = new[] { sumX[j] / sumW[j], sumY[j] / sumW[j] };
                        else
                        {   // empty cluster → re-seed at the point farthest from its center
                            int far = 0; double fd = -1;
                            for (int i = 0; i < pts.Length; i++)
                            {
                                double d = Sq(pts[i], c[labels[i]]);
                                if (d > fd) { fd = d; far = i; }
                            }
                            c[j] = new[] { pts[far][0], pts[far][1] };
                            changed = true;
                        }
                    }
                    if (!changed) break;
                }

                double inertia = 0;
                for (int i = 0; i < pts.Length; i++) inertia += w[i] * Sq(pts[i], c[labels[i]]);
                if (inertia < bestInertia)
                { bestInertia = inertia; bestC = c; bestL = (int[])labels.Clone(); bestIters = it; }
            }
            return (bestC, bestL, bestInertia, bestIters);
        }

        // k-means++ seeding adapted for sample weights
        private static double[][] InitPlusPlus(double[][] pts, double[] w, int k, Random rng)
        {
            var centers = new List<double[]>();
            centers.Add(pts[SampleIndex(w, rng)]);
            var d2 = new double[pts.Length];
            while (centers.Count < k)
            {
                double total = 0;
                for (int i = 0; i < pts.Length; i++)
                {
                    double best = double.PositiveInfinity;
                    foreach (var c in centers) best = Math.Min(best, Sq(pts[i], c));
                    d2[i] = w[i] * best;
                    total += d2[i];
                }
                double pick = rng.NextDouble() * total, acc = 0;
                int chosen = pts.Length - 1;
                for (int i = 0; i < pts.Length; i++)
                {
                    acc += d2[i];
                    if (acc >= pick) { chosen = i; break; }
                }
                centers.Add(pts[chosen]);
            }
            return centers.Select(c => new[] { c[0], c[1] }).ToArray();
        }

        private static int SampleIndex(double[] w, Random rng)
        {
            double pick = rng.NextDouble() * w.Sum(), acc = 0;
            for (int i = 0; i < w.Length; i++) { acc += w[i]; if (acc >= pick) return i; }
            return w.Length - 1;
        }

        private static double Sq(double[] a, double[] b)
        {
            double dx = a[0] - b[0], dy = a[1] - b[1];
            return dx * dx + dy * dy;
        }
    }

    // ════════════════ TSP toolkit: NN · 2-Opt · exact Held-Karp ════════════════
    public static class Tsp
    {
        public static double TourLength(IReadOnlyList<int> tour, double[,] D)
        {
            double len = 0;
            for (int i = 0; i < tour.Count; i++)
                len += D[tour[i], tour[(i + 1) % tour.Count]];
            return len;
        }

        // Nearest-Neighbor, best over every possible starting station
        public static List<int> BestNearestNeighbor(double[,] D)
        {
            int n = D.GetLength(0);
            List<int> best = NearestNeighbor(D, 0);
            double bestLen = TourLength(best, D);
            for (int s = 1; s < n; s++)
            {
                var t = NearestNeighbor(D, s);
                double l = TourLength(t, D);
                if (l < bestLen) { bestLen = l; best = t; }
            }
            return best;
        }

        public static List<int> NearestNeighbor(double[,] D, int start)
        {
            int n = D.GetLength(0);
            var unvisited = new HashSet<int>(Enumerable.Range(0, n));
            unvisited.Remove(start);
            var tour = new List<int> { start };
            while (unvisited.Count > 0)
            {
                int last = tour[^1];
                int nxt = -1; double best = double.PositiveInfinity;
                foreach (int j in unvisited)
                    if (D[last, j] < best) { best = D[last, j]; nxt = j; }
                tour.Add(nxt);
                unvisited.Remove(nxt);
            }
            return tour;
        }

        // 2-Opt with O(1) delta evaluation per move
        public static List<int> TwoOpt(List<int> tour, double[,] D)
        {
            int n = tour.Count;
            bool improved = true;
            while (improved)
            {
                improved = false;
                for (int i = 0; i < n - 1; i++)
                    for (int j = i + 2; j < n; j++)
                    {
                        if (i == 0 && j == n - 1) continue;     // same edge twice
                        int a = tour[i], b = tour[i + 1];
                        int c = tour[j], d = tour[(j + 1) % n];
                        double delta = D[a, c] + D[b, d] - D[a, b] - D[c, d];
                        if (delta < -1e-10)
                        {
                            tour.Reverse(i + 1, j - i);          // reverse segment (i+1 … j)
                            improved = true;
                        }
                    }
            }
            return tour;
        }

        // Exact TSP — Held-Karp dynamic programming, O(2ⁿ·n²). Use for n ≤ 13.
        public static (List<int> tour, double len) HeldKarp(double[,] D)
        {
            int n = D.GetLength(0);
            int full = 1 << n;
            var dp = new double[full, n];
            var par = new int[full, n];
            for (int m = 0; m < full; m++)
                for (int i = 0; i < n; i++) dp[m, i] = double.PositiveInfinity;
            dp[1, 0] = 0;

            for (int mask = 1; mask < full; mask++)
            {
                if ((mask & 1) == 0) continue;                  // paths always start at city 0
                for (int last = 0; last < n; last++)
                {
                    if ((mask & (1 << last)) == 0) continue;
                    double cur = dp[mask, last];
                    if (double.IsPositiveInfinity(cur)) continue;
                    for (int nxt = 0; nxt < n; nxt++)
                    {
                        if ((mask & (1 << nxt)) != 0) continue;
                        int nm = mask | (1 << nxt);
                        double cand = cur + D[last, nxt];
                        if (cand < dp[nm, nxt])
                        { dp[nm, nxt] = cand; par[nm, nxt] = last; }
                    }
                }
            }

            double best = double.PositiveInfinity; int bestLast = 0;
            for (int i = 1; i < n; i++)
            {
                double cand = dp[full - 1, i] + D[i, 0];
                if (cand < best) { best = cand; bestLast = i; }
            }

            var tour = new List<int>();
            int curMask = full - 1, curCity = bestLast;
            while (true)
            {
                tour.Add(curCity);
                if (curCity == 0 && curMask == 1) break;
                int prev = par[curMask, curCity];
                curMask &= ~(1 << curCity);
                curCity = prev;
            }
            tour.Reverse();                                     // starts at 0
            return (tour, best);
        }
    }

    // ════════════════ RelayCommand ════════════════
    public class RelayCommand : ICommand
    {
        private readonly Action _execute;
        public RelayCommand(Action execute) => _execute = execute;
        public bool CanExecute(object? parameter) => true;
        public void Execute(object? parameter) => _execute();
        public event EventHandler? CanExecuteChanged { add { } remove { } }
    }
}
