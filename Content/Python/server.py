from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import uvicorn
import neat
import os
import threading
import webbrowser
import time

app = FastAPI()

# -------------------------------------------------------------------
# Global NEAT state
# -------------------------------------------------------------------
current_net = None
current_genome = None
current_genome_index = 0
all_genomes = []
generation = 0
population = None
lock = threading.Lock()
paused = False

# Dashboard state
episode_log = []
generation_stats = []
best_fitness_ever = 0.0

# Live per-tick state (updated every /observe call)
latest_observation = {
    "rays": [1.0] * 16,
    "dist": 1.0,
    "dirX": 0.0,
    "dirY": 0.0,
    "speed": 0.0,
    "align": 0.0,
    "closest": 1.0,
    "velX": 0.0,
    "velY": 0.0,
}

# Live episode state (updated each episode_end)
live_episode = {
    "fitness": 0.0,
    "wall_hits": 0,
    "best_dist": 1.0,
    "stuck": False,
    "reached": False,
}


def build_observation(raw: dict) -> list:
    rays = [raw.get(f"ray_{i}", 1.0) for i in range(16)]
    extras = [
        raw.get("dist", 1.0),
        raw.get("dirX", 0.0),
        raw.get("dirY", 0.0),
        raw.get("speed", 0.0),
        raw.get("align", 0.0),
        raw.get("closest", 1.0),
        raw.get("velX", 0.0),
        raw.get("velY", 0.0),
    ]
    return rays + extras  # 24 values total


# -------------------------------------------------------------------
# Game endpoints
# -------------------------------------------------------------------
@app.post("/observe")
async def observe(raw: dict):
    global latest_observation
    while paused:
        threading.Event().wait(0.1)

    # Store latest observation for the map
    latest_observation = {
        "rays": [raw.get(f"ray_{i}", 1.0) for i in range(16)],
        "dist": raw.get("dist", 1.0),
        "dirX": raw.get("dirX", 0.0),
        "dirY": raw.get("dirY", 0.0),
        "speed": raw.get("speed", 0.0),
        "align": raw.get("align", 0.0),
        "closest": raw.get("closest", 1.0),
        "velX": raw.get("velX", 0.0),
        "velY": raw.get("velY", 0.0),
    }

    with lock:
        if current_net is None:
            return {"forward": 0.0, "right": 0.0}
        obs = build_observation(raw)
        output = current_net.activate(obs)
        return {
            "forward": float(output[0]),
            "right":   float(output[1])
        }


@app.post("/episode_end")
async def episode_end(data: dict):
    global current_genome_index, current_net, current_genome
    global best_fitness_ever, episode_log, live_episode

    best_dist  = data.get("bestDist", 1.0)
    wall_hits  = data.get("wallHits", 0)
    total_dist = data.get("totalDist", 0.0)
    reached    = data.get("reached", 0)
    stuck      = data.get("stuck", 0)   # UE5 sends 1 if stuck termination fired

    # Base fitness — how close did it get
    fitness = (1.0 - best_dist) * 300.0

    # Big bonus for reaching the checkpoint
    if reached:
        fitness += 1000.0

    # Penalty for wall collisions
    fitness -= wall_hits * 1.5

    # Heavy penalty for getting stuck — being stuck is the worst behavior
    if stuck:
        fitness -= 80.0

    # Never go below 0
    fitness = max(0.0, fitness)

    # Update best ever
    if fitness > best_fitness_ever:
        best_fitness_ever = fitness

    # Update live episode state for dashboard
    live_episode = {
        "fitness": round(fitness, 2),
        "wall_hits": wall_hits,
        "best_dist": round(best_dist, 3),
        "stuck": bool(stuck),
        "reached": bool(reached),
    }

    # Append to episode log
    episode_log.append({
        "generation": generation,
        "genome": current_genome_index,
        "fitness": round(fitness, 2),
        "wall_hits": wall_hits,
        "best_dist": round(best_dist, 3),
        "stuck": bool(stuck),
        "reached": bool(reached),
    })
    if len(episode_log) > 200:
        episode_log.pop(0)

    if reached:
        print(f"*** CHECKPOINT *** Gen {generation} | Genome {current_genome_index} | Fitness: {fitness:.2f}")
    elif stuck:
        print(f"Gen {generation} | Genome {current_genome_index} | Fitness: {fitness:.2f} | WallHits: {wall_hits} | STUCK")
    else:
        print(f"Gen {generation} | Genome {current_genome_index} | Fitness: {fitness:.2f} | WallHits: {wall_hits} | Dist: {best_dist:.3f}")

    with lock:
        if current_genome is not None:
            current_genome.fitness = fitness

        current_genome_index += 1

        if current_genome_index < len(all_genomes):
            genome_id, genome = all_genomes[current_genome_index]
            current_genome = genome
            current_net = neat.nn.FeedForwardNetwork.create(genome, neat_config)
        else:
            current_net = None
            current_genome = None

    return {"status": "ok"}


# -------------------------------------------------------------------
# Dashboard control endpoints
# -------------------------------------------------------------------
@app.post("/pause")
async def pause():
    global paused
    paused = True
    return {"status": "paused"}


@app.post("/resume")
async def resume():
    global paused
    paused = False
    return {"status": "resumed"}


@app.post("/wipe_progress")
async def wipe_progress():
    checkpoint_dir = os.path.join(os.path.dirname(__file__), "checkpoints")
    if os.path.exists(checkpoint_dir):
        for f in os.listdir(checkpoint_dir):
            os.remove(os.path.join(checkpoint_dir, f))
    print("\n>>> Progress wiped. Restart server to begin fresh.")
    return {"status": "wiped"}


@app.get("/state")
async def get_state():
    return {
        "generation": generation,
        "genome": current_genome_index,
        "total_genomes": len(all_genomes),
        "best_fitness": round(best_fitness_ever, 2),
        "paused": paused,
        "episode_log": episode_log[-40:],
        "generation_stats": generation_stats[-100:],
        "live": live_episode,
        "observation": latest_observation,
    }


# -------------------------------------------------------------------
# Dashboard HTML
# -------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return r"""
<!DOCTYPE html>
<html>
<head>
  <title>NEAT City Dashboard</title>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { background: #0f0f0f; color: #e0e0e0; font-family: monospace; padding: 20px; }
    h1 { color: #00ff88; margin-bottom: 20px; font-size: 20px; letter-spacing: 2px; }
    .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
    .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; margin-bottom: 14px; }
    .grid4 { display: grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap: 14px; margin-bottom: 14px; }
    .card { background: #1a1a1a; border: 1px solid #2a2a2a; border-radius: 8px; padding: 14px; }
    .card h2 { font-size: 11px; color: #555; margin-bottom: 10px; text-transform: uppercase; letter-spacing: 1px; }
    .stat { font-size: 30px; font-weight: bold; color: #00ff88; }
    .stat.warn { color: #ffaa00; }
    .stat.danger { color: #ff4444; }
    .stat-sub { font-size: 12px; color: #555; margin-top: 4px; }
    .buttons { display: flex; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }
    button { padding: 7px 18px; border: 1px solid #333; background: #1a1a1a; color: #aaa;
             border-radius: 6px; cursor: pointer; font-family: monospace; font-size: 12px; }
    button:hover { background: #222; border-color: #00ff88; color: #00ff88; }
    button.danger { border-color: #ff4444; color: #ff4444; }
    button.danger:hover { background: #1a0000; }
    button.active { background: #001a0e; border-color: #00ff88; color: #00ff88; }
    .log { height: 260px; overflow-y: auto; font-size: 11px; line-height: 1.9; }
    .log-entry { padding: 1px 0; border-bottom: 1px solid #1a1a1a; display: flex; gap: 8px; }
    .log-entry.reached { color: #00ff88; }
    .log-entry.stuck { color: #ff4444; }
    .log-entry.normal { color: #666; }
    .log-entry .fit { color: #e0e0e0; min-width: 60px; }
    .progress-bar-wrap { background: #111; border-radius: 4px; height: 6px; margin-top: 8px; }
    .progress-bar { background: #00ff88; height: 6px; border-radius: 4px; transition: width 0.3s; }
    .status-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%;
                  background: #00ff88; margin-right: 6px; animation: pulse 1.5s infinite; }
    .status-dot.paused { background: #ffaa00; animation: none; }
    @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
    canvas { width: 100% !important; }
    #map-canvas { display: block; margin: 0 auto; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; margin-left: 6px; }
    .badge.green { background: #002a15; color: #00ff88; }
    .badge.red { background: #2a0000; color: #ff4444; }
    .badge.yellow { background: #2a2000; color: #ffaa00; }
  </style>
</head>
<body>
  <h1>&#9632; NEAT CITY — Training Dashboard</h1>

  <div class="buttons">
    <button id="btn-pause" onclick="togglePause()">&#9646;&#9646; Pause</button>
    <button onclick="location.reload()">&#8635; Refresh</button>
    <button class="danger" onclick="wipeProgress()">&#10005; Wipe Progress</button>
  </div>

  <!-- Top stats row -->
  <div class="grid4">
    <div class="card">
      <h2>Generation</h2>
      <div class="stat" id="gen">—</div>
      <div class="stat-sub" id="genome-progress">Genome — / —</div>
      <div class="progress-bar-wrap"><div class="progress-bar" id="genome-bar" style="width:0%"></div></div>
    </div>
    <div class="card">
      <h2>Best fitness ever</h2>
      <div class="stat" id="best">—</div>
      <div class="stat-sub"><span class="status-dot" id="status-dot"></span><span id="status-text">Running</span></div>
    </div>
    <div class="card">
      <h2>Current episode</h2>
      <div class="stat" id="live-fitness">—</div>
      <div class="stat-sub" id="live-sub">—</div>
    </div>
    <div class="card">
      <h2>Wall hits</h2>
      <div class="stat" id="live-walls">—</div>
      <div class="stat-sub" id="live-dist">dist to goal: —</div>
    </div>
  </div>

  <!-- Chart + Log row -->
  <div class="grid2">
    <div class="card">
      <h2>Fitness over generations</h2>
      <canvas id="chart" height="180"></canvas>
    </div>
    <div class="card">
      <h2>Episode log</h2>
      <div class="log" id="log"></div>
    </div>
  </div>

  <!-- AI Perception Map -->
  <div class="card" style="margin-bottom:14px">
    <h2>AI perception map — live sensor view (updates every genome)</h2>
    <canvas id="map-canvas" width="500" height="500"></canvas>
  </div>

  <script>
    let paused = false;
    let chart = null;
    let lastGenome = -1;

    // ---- Chart setup ----
    function initChart() {
      const ctx = document.getElementById('chart').getContext('2d');
      chart = new Chart(ctx, {
        type: 'line',
        data: {
          labels: [],
          datasets: [
            {
              label: 'Best',
              data: [],
              borderColor: '#00ff88',
              backgroundColor: 'rgba(0,255,136,0.07)',
              tension: 0.3,
              pointRadius: 2,
              fill: true,
            },
            {
              label: 'Avg',
              data: [],
              borderColor: '#4488ff',
              backgroundColor: 'transparent',
              tension: 0.3,
              pointRadius: 2,
              borderDash: [4,3],
            }
          ]
        },
        options: {
          animation: false,
          plugins: { legend: { labels: { color: '#555', font: { family: 'monospace', size: 11 } } } },
          scales: {
            x: { ticks: { color: '#444', font: { size: 10 } }, grid: { color: '#1a1a1a' } },
            y: { ticks: { color: '#444', font: { size: 10 } }, grid: { color: '#1a1a1a' }, beginAtZero: true }
          }
        }
      });
    }

    // ---- Perception map ----
    function drawPerceptionMap(obs) {
      const canvas = document.getElementById('map-canvas');
      const ctx = canvas.getContext('2d');
      const W = canvas.width;
      const H = canvas.height;
      const cx = W / 2;
      const cy = H / 2;
      const maxR = W * 0.42;

      ctx.clearRect(0, 0, W, H);

      // Background
      ctx.fillStyle = '#111';
      ctx.fillRect(0, 0, W, H);

      // Grid circles
      [0.25, 0.5, 0.75, 1.0].forEach(r => {
        ctx.beginPath();
        ctx.arc(cx, cy, maxR * r, 0, Math.PI * 2);
        ctx.strokeStyle = '#1f1f1f';
        ctx.lineWidth = 1;
        ctx.stroke();
      });

      // Grid lines
      for (let i = 0; i < 8; i++) {
        const angle = (i / 8) * Math.PI * 2;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(angle) * maxR, cy + Math.sin(angle) * maxR);
        ctx.strokeStyle = '#1f1f1f';
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // Ray beams
      const rays = obs.rays || [];
      const numRays = rays.length;
      for (let i = 0; i < numRays; i++) {
        const angle = (i / numRays) * Math.PI * 2 - Math.PI / 2;
        const dist = rays[i]; // 0 = obstacle very close, 1 = nothing in range
        const r = dist * maxR;

        // Draw the ray line
        const hitR = dist < 1.0 ? r : maxR;
        const alpha = 0.5;
        const red   = Math.round(255 * (1 - dist));
        const green = Math.round(255 * dist);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(angle) * hitR, cy + Math.sin(angle) * hitR);
        ctx.strokeStyle = `rgba(${red}, ${green}, 50, ${alpha})`;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Draw obstacle dot if hit
        if (dist < 0.98) {
          ctx.beginPath();
          ctx.arc(cx + Math.cos(angle) * hitR, cy + Math.sin(angle) * hitR, 4, 0, Math.PI * 2);
          ctx.fillStyle = `rgb(${red}, ${green}, 50)`;
          ctx.fill();
        }
      }

      // Filled radar polygon (shows obstacle-free area)
      ctx.beginPath();
      for (let i = 0; i < numRays; i++) {
        const angle = (i / numRays) * Math.PI * 2 - Math.PI / 2;
        const r = rays[i] * maxR;
        const x = cx + Math.cos(angle) * r;
        const y = cy + Math.sin(angle) * r;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fillStyle = 'rgba(0,255,136,0.04)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(0,255,136,0.15)';
      ctx.lineWidth = 1;
      ctx.stroke();

      // Objective direction arrow
      const dirX = obs.dirX || 0;
      const dirY = obs.dirY || 0;
      const dirAngle = Math.atan2(dirY, dirX);
      const dist01 = obs.dist || 1.0;
      const arrowLen = maxR * 0.55;

      ctx.beginPath();
      ctx.moveTo(cx, cy);
      const ax = cx + Math.cos(dirAngle) * arrowLen;
      const ay = cy + Math.sin(dirAngle) * arrowLen;
      ctx.lineTo(ax, ay);
      ctx.strokeStyle = '#ffaa00';
      ctx.lineWidth = 2.5;
      ctx.stroke();

      // Arrowhead
      const headLen = 14;
      const headAngle = 0.4;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - headLen * Math.cos(dirAngle - headAngle), ay - headLen * Math.sin(dirAngle - headAngle));
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - headLen * Math.cos(dirAngle + headAngle), ay - headLen * Math.sin(dirAngle + headAngle));
      ctx.strokeStyle = '#ffaa00';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Objective dot (scaled by distance)
      const goalR = dist01 * maxR * 0.9;
      const gx = cx + Math.cos(dirAngle) * goalR;
      const gy = cy + Math.sin(dirAngle) * goalR;
      ctx.beginPath();
      ctx.arc(gx, gy, 7, 0, Math.PI * 2);
      ctx.fillStyle = '#ffaa00';
      ctx.fill();

      // Velocity direction
      const vx = obs.velX || 0;
      const vy = obs.velY || 0;
      const speed = obs.speed || 0;
      if (speed > 0.05) {
        const velAngle = Math.atan2(vy, vx);
        const velLen = maxR * 0.3 * speed;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(velAngle) * velLen, cy + Math.sin(velAngle) * velLen);
        ctx.strokeStyle = 'rgba(100,180,255,0.8)';
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // Agent dot (center)
      ctx.beginPath();
      ctx.arc(cx, cy, 8, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.fillStyle = '#0f0f0f';
      ctx.fill();

      // Legend
      const legends = [
        { color: '#ffaa00', label: '● Objective direction' },
        { color: 'rgba(100,180,255,0.8)', label: '— Velocity' },
        { color: 'rgba(200,50,50,0.8)', label: '— Obstacle ray' },
        { color: 'rgba(50,200,50,0.8)', label: '— Clear ray' },
      ];
      legends.forEach((l, i) => {
        ctx.fillStyle = l.color;
        ctx.font = '11px monospace';
        ctx.fillText(l.label, 10, 20 + i * 18);
      });

      // Closest obstacle indicator
      const closest = obs.closest || 1.0;
      ctx.fillStyle = closest < 0.3 ? '#ff4444' : (closest < 0.6 ? '#ffaa00' : '#00ff88');
      ctx.font = 'bold 12px monospace';
      ctx.fillText(`closest: ${closest.toFixed(2)}`, W - 130, 20);
      ctx.fillStyle = '#555';
      ctx.font = '11px monospace';
      ctx.fillText(`align:   ${(obs.align || 0).toFixed(2)}`, W - 130, 38);
      ctx.fillText(`speed:   ${(obs.speed || 0).toFixed(2)}`, W - 130, 56);
    }

    // ---- Main state fetch ----
    async function fetchState() {
      try {
        const res = await fetch('/state');
        const s = await res.json();

        document.getElementById('gen').textContent = s.generation;
        document.getElementById('best').textContent = s.best_fitness;
        document.getElementById('genome-progress').textContent =
          `Genome ${s.genome} / ${s.total_genomes}`;

        const pct = s.total_genomes > 0 ? (s.genome / s.total_genomes * 100) : 0;
        document.getElementById('genome-bar').style.width = pct + '%';

        // Live episode stats
        const live = s.live || {};
        const liveFit = document.getElementById('live-fitness');
        liveFit.textContent = live.fitness ?? '—';
        liveFit.className = 'stat' + (live.reached ? ' ' : live.stuck ? ' danger' : '');

        let subText = '';
        if (live.reached) subText = '✓ CHECKPOINT REACHED';
        else if (live.stuck) subText = '✗ stuck termination';
        else subText = 'in progress';
        document.getElementById('live-sub').textContent = subText;

        const walls = live.wall_hits ?? '—';
        document.getElementById('live-walls').textContent = walls;
        document.getElementById('live-walls').className = 'stat' + (walls > 10 ? ' danger' : walls > 4 ? ' warn' : '');
        document.getElementById('live-dist').textContent = `dist to goal: ${(live.best_dist ?? 1).toFixed(3)}`;

        // Pause state
        paused = s.paused;
        const dot = document.getElementById('status-dot');
        const btn = document.getElementById('btn-pause');
        if (paused) {
          dot.className = 'status-dot paused';
          document.getElementById('status-text').textContent = 'Paused';
          btn.textContent = '▶ Resume';
          btn.classList.add('active');
        } else {
          dot.className = 'status-dot';
          document.getElementById('status-text').textContent = 'Running';
          btn.textContent = '⏸ Pause';
          btn.classList.remove('active');
        }

        // Episode log
        const log = document.getElementById('log');
        log.innerHTML = (s.episode_log || []).slice().reverse().map(e => {
          const cls = e.reached ? 'reached' : (e.stuck ? 'stuck' : 'normal');
          const tag = e.reached ? '<span class="badge green">REACHED</span>'
                    : e.stuck   ? '<span class="badge red">STUCK</span>' : '';
          return `<div class="log-entry ${cls}">
            <span>G${e.generation}/#${e.genome}</span>
            <span class="fit">${e.fitness}</span>
            <span>hits:${e.wall_hits}</span>
            <span>d:${e.best_dist}</span>
            ${tag}
          </div>`;
        }).join('');

        // Chart
        if (chart && s.generation_stats && s.generation_stats.length > 0) {
          chart.data.labels = s.generation_stats.map(g => 'G' + g.generation);
          chart.data.datasets[0].data = s.generation_stats.map(g => g.best);
          chart.data.datasets[1].data = s.generation_stats.map(g => g.avg);
          chart.update();
        }

        // Perception map — redraw every time (live every second)
        if (s.observation) {
          drawPerceptionMap(s.observation);
        }

      } catch(e) {
        console.log('Server not ready');
      }
    }

    async function togglePause() {
      await fetch(paused ? '/resume' : '/pause', { method: 'POST' });
      fetchState();
    }

    async function wipeProgress() {
      if (!confirm('Wipe all checkpoints? Cannot be undone.')) return;
      await fetch('/wipe_progress', { method: 'POST' });
      alert('Wiped. Restart the server to begin fresh.');
    }

    initChart();
    fetchState();
    setInterval(fetchState, 800);
  </script>
</body>
</html>
"""


# -------------------------------------------------------------------
# NEAT
# -------------------------------------------------------------------
neat_config = None


def eval_genomes(genomes, config):
    global all_genomes, current_genome_index, current_genome, current_net, generation
    global generation_stats

    with lock:
        all_genomes = genomes
        current_genome_index = 0
        genome_id, genome = genomes[0]
        current_genome = genome
        current_net = neat.nn.FeedForwardNetwork.create(genome, config)
        generation += 1

    print(f"\n=== Generation {generation} | Population: {len(genomes)} genomes ===")

    while True:
        with lock:
            all_done = current_genome_index >= len(all_genomes)
        if all_done:
            break
        threading.Event().wait(0.1)

    # Record generation stats
    fitnesses = [g.fitness for _, g in genomes if g.fitness is not None]
    if fitnesses:
        generation_stats.append({
            "generation": generation,
            "best": round(max(fitnesses), 2),
            "avg": round(sum(fitnesses) / len(fitnesses), 2),
        })


def run_neat():
    global neat_config, population
    config_path = os.path.join(os.path.dirname(__file__), "config-neat.txt")
    neat_config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path
    )

    checkpoint_dir = os.path.join(os.path.dirname(__file__), "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_prefix = os.path.join(checkpoint_dir, "neat-checkpoint-")

    existing = [
        f for f in os.listdir(checkpoint_dir)
        if f.startswith("neat-checkpoint-") and not f.endswith(".txt")
    ]

    if existing:
        latest = sorted(existing, key=lambda x: int(x.split("-")[-1]))[-1]
        checkpoint_path = os.path.join(checkpoint_dir, latest)
        print(f"\n>>> Resuming from checkpoint: {latest}")
        population = neat.Checkpointer.restore_checkpoint(checkpoint_path)
        population.config = neat_config
    else:
        print("\n>>> No checkpoint found, starting fresh")
        population = neat.Population(neat_config)

    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(neat.StatisticsReporter())
    population.add_reporter(neat.Checkpointer(
        generation_interval=1,
        filename_prefix=checkpoint_prefix
    ))

    population.run(eval_genomes, n=1000)


def open_browser():
    time.sleep(1.5)
    webbrowser.open("http://127.0.0.1:8000")


if __name__ == "__main__":
    neat_thread = threading.Thread(target=run_neat, daemon=True)
    neat_thread.start()

    browser_thread = threading.Thread(target=open_browser, daemon=True)
    browser_thread.start()

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")