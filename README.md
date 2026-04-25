<div align="center">

# 🧠 NEAT City

### Neuroevolution of Augmenting Topologies in Unreal Engine 5

*An autonomous agent learns to navigate an obstacle-filled arena: evolving its own neural network from scratch, one generation at a time.*

<br/>

![Unreal Engine 5](https://img.shields.io/badge/Unreal%20Engine-5-black?style=for-the-badge&logo=unrealengine&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![NEAT](https://img.shields.io/badge/Algorithm-NEAT-FF6B35?style=for-the-badge)
![Blueprint](https://img.shields.io/badge/UE5-Blueprint%20Only-0072C6?style=for-the-badge)

<br/>

 **Academic Project** — Neural Networks and Genetic Algorithms · 2025–2026

</div>

---

## 📖 Overview

NEAT City is a real-time reinforcement learning environment that trains an autonomous agent using the **NEAT** (NeuroEvolution of Augmenting Topologies) algorithm. The agent lives inside Unreal Engine 5 and must navigate an obstacle-filled top-down arena to reach a goal, starting with zero knowledge and evolving a strategy over generations.

What makes NEAT special is that it evolves **both the weights and the topology** of a neural network simultaneously using a genetic algorithm. Networks start minimal (just inputs → outputs) and grow hidden neurons and connections only when evolution demands it.

The entire UE5 side is implemented in **Blueprint only**, no C++ modifications. UE5 communicates with a Python NEAT training server via a JSON REST API bridge (VaRest plugin).

---

## ✨ Features

- 🎮 **Full UE5 Blueprint environment**: character movement, physics, collision, episode management
- 👁️ **16-ray sensor system**: LIDAR-style raycasts feeding the neural network
- 🧬 **NEAT evolution**: topology and weights evolve from a minimal network
- 🌐 **REST API bridge**: VaRest (UE5) ↔ FastAPI (Python) JSON communication
- 📊 **Live training dashboard**: real-time fitness chart, episode log, and sensor radar
- 💾 **Checkpoint persistence**: training resumes automatically across sessions
- ⏸️ **Pause / Resume / Wipe**: full training control from the browser

---

## 🏗️ Architecture

```
┌──────────────────────────────┐         ┌─────────────────────────────┐
│      Unreal Engine 5         │         │         Python Server       │
│                              │         │                             │
│  ┌──────────────────────┐    │  JSON   │  ┌────────────────────────┐ │
│  │  BP_TopDownCharacter │───────────────▶│  FastAPI  /observe      │ │
│  │  • 16 raycasts       │    │  POST   │  │  neat_net.activate(obs) ││
│  │  • 24 observations   │◀───────────────│  → {forward, right}     │ │
│  │  • episode timer     │    │         │  └────────────────────────┘ │
│  │  • fitness tracking  │    │         │                             │
│  └──────────┬───────────┘    │         │  ┌────────────────────────┐ │
│             │ episode end    │  JSON   │  │  FastAPI  /episode_end │ │
│             └───────────────────────▶│  │  genome.fitness = score │ │
│                              │  POST   │  │  → next genome         │ │
│                              │         │  └────────────────────────┘ │
│                              │         │                             │
│                              │         │  ┌────────────────────────┐ │
│                              │         │  │  NEAT Training Loop    │ │
│                              │         │  │  • Population: 10      │ │
│                              │         │  │  • Speciation          │ │
│                              │         │  │  • Checkpointing       │ │
│                              │         │  └────────────────────────┘ │
└──────────────────────────────┘         └─────────────────────────────┘
                                                      │
                                         ┌────────────▼─────────────┐
                                         │  Dashboard localhost:8000│
                                         │  • Fitness chart         │
                                         │  • Sensor radar          │
                                         │  • Episode log           │
                                         └──────────────────────────┘
```

---

## 🧬 Observation Space

The agent perceives the world through **24 scalar inputs** fed to the NEAT network each tick:

| Index | Signal | Range | Description |
|-------|--------|-------|-------------|
| 0–15 | `ray_0` … `ray_15` | [0, 1] | Normalised raycast distances (0 = obstacle touching, 1 = clear) |
| 16 | `dist` | [0, 1] | Normalised distance to objective |
| 17–18 | `dirX`, `dirY` | [−1, 1] | Unit vector toward the goal |
| 19 | `speed` | [0, 1] | Normalised agent speed |
| 20 | `align` | [−1, 1] | Dot(movement direction, goal direction) |
| 21 | `closest` | [0, 1] | min(all 16 rays), nearest obstacle signal |
| 22–23 | `velX`, `velY` | [−1, 1] | Normalised velocity vector |

**Outputs:** `forward` ∈ [−1, 1], `right` ∈ [−1, 1], applied directly to `Add Movement Input` each tick via the `tanh` activation function.

---

## 🏆 Fitness Function

```python
fitness = (1.0 - best_dist) * 300.0   # closeness to goal (primary signal)
if reached:   fitness += 1000.0        # large bonus for reaching checkpoint
fitness -= wall_hits * 1.5             # mild collision penalty
if stuck:     fitness -= 80.0          # heavy penalty for standing still
fitness = max(0.0, fitness)            # never negative (breaks NEAT speciation)
```

| Term | Effect |
|------|--------|
| `best_dist` | Minimum distance achieved during episode: rewards brief progress |
| `+1000` checkpoint | Sharp fitness cliff NEAT reliably exploits once any genome crosses it |
| `−1.5` per wall hit | Discourages wall-hugging without punishing early exploration |
| `−80` stuck | Prevents the "stand still" local optimum |

---

## 📁 Project Structure

***Please Note:** The following project structure is subject-to-change, python-related content might be available elsewhere, such as NEATCity_AI/Content/Python or other locations.*

```
NEATCity_AI/
├── server.py           # FastAPI server + NEAT training loop + dashboard
├── config-neat.txt     # NEAT hyperparameters
├── checkpoints/        # Auto-generated checkpoint files (git-ignored)
└── README.md

NEATCity/               # Unreal Engine 5 project
├── Content/
│   └── TopDown/
│       └── Blueprints/
│           ├── BP_TopDownCharacter.uasset   # Agent: sensors, obs, episode mgmt
│           ├── BP_TopDownController.uasset  # Input handling
│           └── BP_Checkpoint.uasset         # Goal actor with overlap detection
├── Config/
└── NEATCity.uproject
```

---

## 🚀 Getting Started

### Prerequisites

- **Unreal Engine 5.x** (tested on 5.7.4+)
- **Python 3.10+**
- **VaRest Plugin** — install via UE5 Marketplace (free) or Edit → Plugins

### Python Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/NEATCity.git
cd NEATCity/NEATCity_AI

# Install dependencies
pip install fastapi uvicorn neat-python

# Start the training server
python server.py
```

The browser opens automatically at `http://localhost:8000` showing the training dashboard.

### UE5 Setup

1. Open `NEATCity.uproject` in Unreal Engine 5
2. Enable the **VaRest** plugin (Edit → Plugins → search "VaRest" → Enable → Restart)
3. Open the level and press **Play**
4. The agent will begin sending observations to the Python server immediately

> **Order matters:** Start `server.py` before pressing Play in UE5. The agent silently returns `{forward: 0, right: 0}` if no server is found.

---

## ⚙️ NEAT Configuration

Key parameters in `config-neat.txt`:

```ini
[NEAT]
pop_size               = 10      # agents per generation
fitness_threshold      = 10000   # effectively infinite — run until stopped

[DefaultGenome]
num_inputs             = 24      # 16 rays + 8 scalar signals
num_outputs            = 2       # forward, right
num_hidden             = 0       # starts minimal; grows via mutation
activation_default     = tanh    # outputs bounded to [−1, 1]
conn_add_prob          = 0.5     # high structural mutation rate
node_add_prob          = 0.3

[DefaultSpeciesSet]
compatibility_threshold = 3.0    # species separation threshold

[DefaultStagnation]
max_stagnation         = 15      # species eliminated after 15 stale generations
```

---

## 📊 Training Dashboard

The dashboard at `localhost:8000` provides full visibility into the training process:

```
┌──────────────┬──────────────┬──────────────┬──────────────┐
│  Generation  │  Best Fitness│  Ep. Fitness │  Wall Hits   │
│     42       │   1147.30    │   312.00     │      2       │
└──────────────┴──────────────┴──────────────┴──────────────┘

  Fitness ▲                              Episode Log
  1200 ┤                    ╭──         G42/#3  1147.30  ✓ REACHED
   900 ┤               ╭────╯           G42/#2   312.00  hits:2 d:0.112
   600 ┤          ╭────╯                G42/#1     0.00  ✗ STUCK
   300 ┤──────────╯                     G41/#8   287.50  hits:1 d:0.224
     0 └─────────────────────── Gen     ...
        1   10   20   30   40   50

  [AI Perception Radar — live sensor view]
  16 coloured rays · orange objective arrow · blue velocity
```

---

## 📈 Observed Training Progression

| Phase | Generations | Behaviour |
|-------|-------------|-----------|
| 🎲 Random | 1–10 | Constant direction, frequent wall collisions, near-zero fitness |
| 🧱 Wall-following | 10–20 | Learns to slide along walls without getting stuck |
| 🎯 Direct approach | 20–30 | Exploits `dirX`/`dirY`/`align` inputs to move toward goal |
| 🏆 First checkpoint | 15–30 | First genome reaches goal; fitness cliff triggers rapid convergence |
| 🧭 Circumnavigation | 30+ | Agent deviates from direct path to navigate around obstacles |

---

## 💾 Checkpoint Resumption

Training is automatically saved every generation:

```bash
# Checkpoints are saved to:
NEATCity_AI/checkpoints/neat-checkpoint-1
NEATCity_AI/checkpoints/neat-checkpoint-2
...

# On restart, the latest checkpoint is auto-detected:
>>> Resuming from checkpoint: neat-checkpoint-42

# Wipe all progress (via dashboard button or manually):
rm NEATCity_AI/checkpoints/*
```

---

## 🔌 API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Training dashboard (HTML) |
| `/observe` | POST | Receive 24-value observation, return `{forward, right}` |
| `/episode_end` | POST | Receive fitness report, advance to next genome |
| `/state` | GET | Full training state JSON for dashboard polling |
| `/pause` | POST | Pause training (agent stops moving) |
| `/resume` | POST | Resume training |
| `/wipe_progress` | POST | Delete all checkpoint files |

---

## 🔬 How NEAT Works

```
Generation N
    │
    ├── Genome 0 → UE5 runs episode (20s) → fitness: 47.2
    ├── Genome 1 → UE5 runs episode (20s) → fitness: 0.0  (stuck)
    ├── Genome 2 → UE5 runs episode (8s)  → fitness: 1147.3 ✓ REACHED
    │   ...
    └── Genome 9 → UE5 runs episode (20s) → fitness: 128.5
         │
         ▼
    Selection → best genomes survive
    Crossover → exchange connection genes (aligned by innovation number)
    Mutation  → perturb weights / add nodes / add connections
    Speciation → group by structural similarity; compete within species
         │
         ▼
    Generation N+1  (networks are now slightly more complex and better)
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Game Engine | Unreal Engine 5 (Blueprint only) |
| AI Bridge | VaRest Plugin (UE5) + FastAPI (Python) |
| NEAT Library | neat-python |
| Web Dashboard | FastAPI + HTML5 Canvas + Chart.js |
| Serialisation | JSON over HTTP (localhost:8000) |
| Persistence | neat-python Checkpointer (pickle) |

---

## 📚 References

- Stanley, K. O., & Miikkulainen, R. (2002). *Evolving Neural Networks through Augmenting Topologies*. Evolutionary Computation, 10(2), 99–127.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- McIntyre, A. et al. (2019). neat-python. [github.com/CodeReclaimers/neat-python](https://github.com/CodeReclaimers/neat-python)
- Epic Games. (2024). Unreal Engine 5 Documentation. [docs.unrealengine.com](https://docs.unrealengine.com)

---

<div align="center">

Made with sleepness nights and way too many Blueprint nodes<br>
**© Mihnea Gîrbăcică**, All Rights Reserved


</div>
