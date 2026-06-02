"""
============================================================
CONSTRUCTION PASSENGER ELEVATOR TRAFFIC ANALYSIS SIMULATOR
Professional Planning Tool — Otis/KONE Methodology
============================================================

Implements:
  • EN 81-20 / ISO 4190-1 / CIBSE Guide D elevator planning calculations
  • Round Trip Time (RTT) analysis
  • Handling Capacity (HC%) — 5-minute peak
  • Average Waiting Time (AWT) estimation
  • Interval (INT) between car arrivals
  • Up-peak, down-peak, inter-floor traffic modes
  • Poisson discrete-event passenger arrival simulation
  • Multi-elevator group scheduling (SCAN/LOOK/Nearest Car)
  • Shift change surge modelling (construction-specific)
  • PDF + PNG report output

Usage:
  python lift_sim.py                          # default config
  python lift_sim.py --config project.json    # custom config
  python lift_sim.py --export-config          # export default config
"""

import math, json, random, argparse, os, heapq
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Tuple
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, HRFlowable, PageBreak
)

# ─────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────

@dataclass
class ElevatorSpec:
    name: str                        = "Elevator 1"
    rated_capacity_persons: int      = 16
    rated_capacity_kg: int           = 1200
    rated_speed_mps: float           = 0.9
    door_open_time_s: float          = 3.0
    door_close_time_s: float         = 3.5
    acceleration_mps2: float         = 0.6
    loading_factor: float            = 0.80

@dataclass
class BuildingSpec:
    total_floors: int                = 20
    floor_height_m: float            = 3.0
    ground_floor: int                = 1
    occupied_population: int         = 400

@dataclass
class ShiftSpec:
    name: str                        = "Day Shift"
    start_hour: float                = 7.0
    end_hour: float                  = 15.0
    workers: int                     = 200
    break_hour: float                = 11.5
    break_duration_min: float        = 20.0

@dataclass
class SimConfig:
    project_name: str                = "Elevator Traffic Study"
    project_ref: str                 = "CSA-2026-001"
    prepared_by: str                 = "Site Planning Team"
    date: str                        = ""

    building: BuildingSpec           = field(default_factory=BuildingSpec)
    elevators: List[ElevatorSpec]            = field(default_factory=lambda: [
        ElevatorSpec("Elevator 1", 16, 1200, 0.9),
        ElevatorSpec("Elevator 2", 16, 1200, 0.9),
    ])
    shifts: List[ShiftSpec]          = field(default_factory=lambda: [
        ShiftSpec("Day Shift",   7.0,  15.0, 200, 11.5, 20),
        ShiftSpec("Swing Shift", 15.0, 23.0, 150, 19.0, 20),
    ])

    algorithm: str                   = "nearest"
    simulation_duration_min: int     = 60
    random_seed: int                 = 42

    target_awt_s: float              = 60.0
    target_hc_pct: float             = 12.0
    target_interval_s: float         = 90.0

    output_dir: str                  = "elevator_sim_output"
    report_filename: str             = "elevator_traffic_report.pdf"


# ─────────────────────────────────────────────────────────────
# ANALYTICAL ENGINE  (CIBSE Guide D / ISO 4190-1)
# ─────────────────────────────────────────────────────────────

class AnalyticalEngine:
    def __init__(self, config: SimConfig):
        self.cfg  = config
        self.bldg = config.building

    def floor_travel_time(self, elevator: ElevatorSpec, floors: int) -> float:
        dist   = floors * self.bldg.floor_height_m
        a, v   = elevator.acceleration_mps2, elevator.rated_speed_mps
        d_acc  = v**2 / (2*a)
        if dist <= 2*d_acc:
            return 2*math.sqrt(dist/a)
        return 2*(v/a) + (dist - 2*d_acc)/v

    def probable_stops(self, N, P, cap):
        N = max(N-1, 1); P = min(P, cap)
        return max(1.0, N*(1-((N-1)/N)**P))

    def highest_reversal_floor(self, N, P, cap):
        N = max(N-1, 1); P = min(P, cap)
        H = N - N*((N-1)/N)**P
        return self.bldg.ground_floor + max(1, H)

    def round_trip_time(self, elevator: ElevatorSpec) -> dict:
        N  = self.bldg.total_floors
        P  = round(elevator.rated_capacity_persons * elevator.loading_factor)
        S  = self.probable_stops(N, P, elevator.rated_capacity_persons)
        H  = self.highest_reversal_floor(N, P, elevator.rated_capacity_persons)
        t_up   = self.floor_travel_time(elevator, int(H)-self.bldg.ground_floor)
        t_down = self.floor_travel_time(elevator, int(H)-self.bldg.ground_floor)
        t_doors = (S+1)*(elevator.door_open_time_s+elevator.door_close_time_s)
        t_pax   = P*1.2
        rtt = t_up+t_down+t_doors+t_pax
        return dict(
            rtt_s=round(rtt,1), rtt_min=round(rtt/60,2),
            probable_stops=round(S,2), highest_reversal_floor=round(H,1),
            passengers_per_trip=P,
            t_travel_up_s=round(t_up,1), t_travel_down_s=round(t_down,1),
            t_doors_s=round(t_doors,1), t_passengers_s=round(t_pax,1),
            single_floor_time_s=round(self.floor_travel_time(elevator,1),2),
        )

    def interval(self, rtt_s, n): return rtt_s/max(1,n)

    def handling_capacity(self, elevator, rtt_s, n):
        P  = round(elevator.rated_capacity_persons*elevator.loading_factor)
        hc = (300/rtt_s)*n*P
        return dict(
            hc_persons_5min=round(hc),
            hc_percentage=round(hc/max(1,self.bldg.occupied_population)*100,2),
            trips_per_5min=round((300/rtt_s)*n,2),
        )

    def awt(self, interval_s): return interval_s*0.55

    def analyse_group(self) -> dict:
        n  = len(self.cfg.elevators)
        individual = []
        for elevator in self.cfg.elevators:
            r = self.round_trip_time(elevator)
            h = self.handling_capacity(elevator, r["rtt_s"], 1)
            individual.append({**r, **h, "elevator_name": elevator.name,
                                "speed_mps": elevator.rated_speed_mps,
                                "capacity_persons": elevator.rated_capacity_persons})
        avg_rtt   = sum(r["rtt_s"] for r in individual)/n
        grp_hc    = self.handling_capacity(self.cfg.elevators[0], avg_rtt, n)
        grp_int   = self.interval(avg_rtt, n)
        grp_awt   = self.awt(grp_int)
        req_awt   = math.ceil(avg_rtt/(self.cfg.target_awt_s/0.55*2))
        P0        = round(self.cfg.elevators[0].rated_capacity_persons*self.cfg.elevators[0].loading_factor)
        req_hc    = math.ceil((self.cfg.target_hc_pct/100*self.bldg.occupied_population)/
                              (300/avg_rtt*P0))
        return dict(
            individual=individual,
            group=dict(n_elevators=n, avg_rtt_s=round(avg_rtt,1),
                       interval_s=round(grp_int,1), awt_s=round(grp_awt,1), **grp_hc),
            requirements=dict(
                recommended_elevators_for_awt=max(1,req_awt),
                recommended_elevators_for_hc=max(1,req_hc),
                meets_awt_target=grp_awt<=self.cfg.target_awt_s,
                meets_hc_target=grp_hc["hc_percentage"]>=self.cfg.target_hc_pct,
                meets_interval_target=grp_int<=self.cfg.target_interval_s,
            )
        )


# ─────────────────────────────────────────────────────────────
# DISCRETE-EVENT SIMULATION
# ─────────────────────────────────────────────────────────────

@dataclass
class Passenger:
    pid: int; origin: int; destination: int; arrival_time: float
    board_time: float = None; exit_time: float = None
    @property
    def wait_time(self):   return (self.board_time-self.arrival_time) if self.board_time else None
    @property
    def travel_time(self): return (self.exit_time-self.board_time)   if self.exit_time  else None
    @property
    def direction(self):   return "up" if self.destination>self.origin else "down"

class SimElevator:
    def __init__(self, spec, lid):
        self.spec=spec; self.id=lid; self.floor=1; self.direction=None
        self.state="idle"; self.passengers=[]; self.total_distance=0
        self.total_trips=0; self.stops=0
    @property
    def is_full(self):  return len(self.passengers)>=self.spec.rated_capacity_persons
    @property
    def util_pct(self): return len(self.passengers)/self.spec.rated_capacity_persons*100

class DiscreteEventSim:
    def __init__(self, config: SimConfig, ae: AnalyticalEngine):
        self.cfg=config; self.ae=ae
        random.seed(config.random_seed); np.random.seed(config.random_seed)
        self._reset()

    def _reset(self):
        self.time=0.0
        self.elevators=[SimElevator(s,i) for i,s in enumerate(self.cfg.elevators)]
        self.waiting=defaultdict(list)
        self.completed=[]; self.all_pax=[]; self._pid=0
        self._events=[]; self._seq=0; self.ts=[]

    def _push(self,t,et,d):
        self._seq+=1
        heapq.heappush(self._events,(t,self._seq,et,d))

    def _gen_shift(self, shift: ShiftSpec, t0=0.0):
        N=self.cfg.building.total_floors; G=self.cfg.building.ground_floor
        dur=(shift.end_hour-shift.start_hour)*3600
        brk=shift.break_hour-shift.start_hour  # hours from shift start
        periods=[
            (0,          300,                   8.0, "up"),
            (300,        brk*3600-300,           0.3, "inter"),
            (brk*3600-300, brk*3600,             5.0, "down"),
            (brk*3600,   brk*3600+shift.break_duration_min*60, 4.0, "up"),
            (dur-600,    dur,                    7.0, "down"),
        ]
        base=shift.workers/dur
        for (ps,pe,mult,mode) in periods:
            ps=max(0,ps); pe=min(dur,pe)
            if pe<=ps: continue
            rate=base*mult; t=ps
            while t<pe:
                t+=-np.log(max(np.random.random(),1e-10))/max(rate,0.001)
                if t>=pe: break
                abs_t=t0+t
                upper=[f for f in range(1,N+1) if f!=G]
                if mode=="up":    org=G; dst=random.choice(upper)
                elif mode=="down":org=random.choice(upper); dst=G
                else:
                    org=random.randint(1,N)
                    dst=random.choice([f for f in range(1,N+1) if f!=org])
                p=Passenger(self._pid,org,dst,abs_t)
                self._pid+=1; self.all_pax.append(p)
                self._push(abs_t,"arrival",p)

    def _best_elevator(self, p: Passenger):
        algo=self.cfg.algorithm
        avail=[l for l in self.elevators if not l.is_full] or self.elevators
        if algo=="nearest":
            def sc(l):
                d=abs(l.floor-p.origin)
                if l.direction and l.direction!=p.direction and l.passengers: d+=self.cfg.building.total_floors
                return d
            return min(avail,key=sc)
        elif algo in("scan","look"):
            def sc2(l):
                d=abs(l.floor-p.origin)
                if l.direction==p.direction: d-=2
                if l.state=="idle": d-=1
                return d
            return min(avail,key=sc2)
        return min(avail,key=lambda l:len(l.passengers))

    def _next_stop(self, l: SimElevator):
        dests  =set(p.destination for p in l.passengers)
        pickups=set(f for f,ps in self.waiting.items() if ps)
        targets=sorted(dests|pickups)
        if not targets: return None
        algo=self.cfg.algorithm
        if algo=="scan":
            d=l.direction or "up"
            ahead=[f for f in targets if (f>=l.floor if d=="up" else f<=l.floor)]
            if ahead: return (min(ahead) if d=="up" else max(ahead))
            return (max(targets) if d=="up" else min(targets))
        elif algo=="look":
            d=l.direction or "up"
            ahead=[f for f in targets if (f>l.floor if d=="up" else f<l.floor)]
            if ahead: return (min(ahead) if d=="up" else max(ahead))
            behind=[f for f in targets if (f<l.floor if d=="up" else f>l.floor)]
            if behind: return (max(behind) if d=="up" else min(behind))
            return targets[0]
        return min(targets,key=lambda f:abs(f-l.floor))

    def _dispatch_to(self, l: SimElevator, tgt: int):
        if l.floor==tgt: self._open_door(l); return
        floors=abs(tgt-l.floor)
        l.direction="up" if tgt>l.floor else "down"
        l.state="moving"; l.total_distance+=floors; l.floor=tgt
        self._push(self.time+self.ae.floor_travel_time(l.spec,floors),"arrive",l)

    def _open_door(self, l: SimElevator):
        l.state="door_open"; l.stops+=1
        off=[p for p in l.passengers if p.destination==l.floor]
        for p in off: p.exit_time=self.time; self.completed.append(p)
        l.passengers=[p for p in l.passengers if p.destination!=l.floor]
        boarded=0
        while self.waiting[l.floor] and not l.is_full:
            p=self.waiting[l.floor].pop(0)
            p.board_time=self.time+l.spec.door_open_time_s/2
            l.passengers.append(p); boarded+=1
        if boarded: l.total_trips+=1
        dt=l.spec.door_open_time_s+l.spec.door_close_time_s+boarded*1.2
        self._push(self.time+dt,"door_close",l)

    def _snap_ts(self):
        ws=[p.wait_time for p in self.completed if p.wait_time is not None]
        self.ts.append(dict(
            time_s=round(self.time,1),
            completed=len(self.completed),
            waiting=sum(len(v) for v in self.waiting.values()),
            avg_wait_s=round(float(np.mean(ws)),1) if ws else 0,
            p95_wait_s=round(float(np.percentile(ws,95)),1) if len(ws)>=5 else 0,
            util_pct=round(float(np.mean([l.util_pct for l in self.elevators])),1),
        ))

    def run(self) -> dict:
        for i,shift in enumerate(self.cfg.shifts):
            t0=max(0,(shift.start_hour-self.cfg.shifts[0].start_hour)*3600)
            self._gen_shift(shift,t0)
        end=self.cfg.simulation_duration_min*60
        next_rec=0.0
        while self._events:
            t,seq,et,d=heapq.heappop(self._events)
            if t>end: break
            self.time=t
            if self.time>=next_rec: self._snap_ts(); next_rec+=30
            if et=="arrival":
                p=d; self.waiting[p.origin].append(p)
                l=self._best_elevator(p)
                if l.state=="idle": self._dispatch_to(l,p.origin)
            elif et=="arrive":
                self._open_door(d)
            elif et=="door_close":
                l=d; l.state="idle"
                nxt=self._next_stop(l)
                if nxt is not None: self._dispatch_to(l,nxt)
                else: l.direction=None
        return self._summarise()

    def _summarise(self):
        def stats(arr):
            if not arr: return dict(mean=0,p50=0,p95=0,p99=0,max=0,min=0)
            a=np.array(arr)
            return dict(mean=round(float(np.mean(a)),1),
                        p50=round(float(np.percentile(a,50)),1),
                        p95=round(float(np.percentile(a,95)),1),
                        p99=round(float(np.percentile(a,99)),1),
                        max=round(float(np.max(a)),1),
                        min=round(float(np.min(a)),1))
        ws=[p.wait_time   for p in self.completed if p.wait_time   is not None]
        ts=[p.travel_time for p in self.completed if p.travel_time is not None]
        return dict(
            total_arrived=len(self.all_pax),
            total_completed=len(self.completed),
            total_stranded=len(self.all_pax)-len(self.completed),
            wait_time=stats(ws), travel_time=stats(ts),
            elevator_stats=[dict(name=l.spec.name,trips=l.total_trips,stops=l.stops,
                             distance_m=round(l.total_distance*self.cfg.building.floor_height_m),
                             avg_util_pct=round(l.util_pct,1)) for l in self.elevators],
            time_series=self.ts,
            _completed=self.completed,
        )


# ─────────────────────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────────────────────

BC="#1a3a5c"; AC="#e85d04"; GC="#2d6a4f"; WC="#f4a261"; DC="#e63946"; LB="#f8f9fa"; GD="#dee2e6"

def _style():
    plt.rcParams.update({
        "font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
        "axes.grid":True,"grid.color":GD,"grid.linewidth":0.6,
        "axes.facecolor":LB,"figure.facecolor":"white","font.size":9,
    })

def make_charts(ae: dict, sim: dict, cfg: SimConfig, outdir: str) -> list:
    os.makedirs(outdir,exist_ok=True); _style(); paths=[]

    # ── Chart 1: RTT breakdown + HC gauge ──
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    fig.suptitle("Round Trip Time & Handling Capacity",fontsize=13,fontweight="bold",color=BC,y=1.01)
    ind=ae["individual"]; names=[d["elevator_name"] for d in ind]; x=np.arange(len(names)); w=0.45
    t_up  =[d["t_travel_up_s"]   for d in ind]
    t_dn  =[d["t_travel_down_s"] for d in ind]
    t_dr  =[d["t_doors_s"]       for d in ind]
    t_px  =[d["t_passengers_s"]  for d in ind]
    ax=axes[0]
    b1=ax.bar(x,t_up,w,label="Travel Up",  color=BC,  alpha=0.9)
    b2=ax.bar(x,t_dn,w,label="Travel Down",color="#4a7fa5",alpha=0.9,
              bottom=np.array(t_up))
    b3=ax.bar(x,t_dr,w,label="Door Times", color=WC,  alpha=0.9,
              bottom=np.array(t_up)+np.array(t_dn))
    b4=ax.bar(x,t_px,w,label="Pax Transfer",color=AC, alpha=0.9,
              bottom=np.array(t_up)+np.array(t_dn)+np.array(t_dr))
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("Time (s)"); ax.set_title("RTT Component Breakdown"); ax.legend(fontsize=8)
    for i,d in enumerate(ind):
        ax.text(i,d["rtt_s"]+2,f'{d["rtt_s"]}s',ha="center",fontsize=9,fontweight="bold",color=BC)

    ax2=axes[1]; grp=ae["group"]; tgt=cfg.target_hc_pct
    cats=[d["elevator_name"] for d in ind]+["GROUP"]
    vals=[d["hc_percentage"] for d in ind]+[grp["hc_percentage"]]
    bcs=[GC if v>=tgt else DC for v in vals]
    bars=ax2.barh(cats,vals,color=bcs,alpha=0.85,height=0.45)
    ax2.axvline(tgt,color=AC,linestyle="--",linewidth=1.5,label=f"Target {tgt}%")
    ax2.set_xlabel("HC (%)"); ax2.set_title("5-Min Handling Capacity"); ax2.legend(fontsize=8)
    for bar,val in zip(bars,vals):
        ax2.text(val+0.15,bar.get_y()+bar.get_height()/2,f"{val:.1f}%",va="center",fontsize=9,fontweight="bold")
    plt.tight_layout()
    p=os.path.join(outdir,"chart_rtt.png"); plt.savefig(p,dpi=150,bbox_inches="tight"); plt.close(); paths.append(p)

    # ── Chart 2: Interval sensitivity + wait time over time ──
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    fig.suptitle("Service Level Analysis",fontsize=13,fontweight="bold",color=BC,y=1.01)
    nr=list(range(1,9)); avg_rtt=ae["group"]["avg_rtt_s"]
    ints=[avg_rtt/n for n in nr]; awts=[i*0.55 for i in ints]
    ax=axes[0]
    ax.plot(nr,ints,"o-",color=BC,linewidth=2,markersize=6,label="Interval (s)")
    ax.plot(nr,awts,"s--",color=AC,linewidth=1.5,markersize=5,label="Est. AWT (s)")
    ax.axhline(cfg.target_awt_s,color=DC,linestyle=":",linewidth=1.5,label=f"AWT Target {cfg.target_awt_s}s")
    ax.axhline(cfg.target_interval_s,color=WC,linestyle=":",linewidth=1.5,label=f"INT Target {cfg.target_interval_s}s")
    ax.axvline(len(cfg.elevators),color=GC,linestyle="-",linewidth=1.5,alpha=0.7,label=f"Current ({len(cfg.elevators)} elevators)")
    ax.set_xlabel("Number of Elevators"); ax.set_ylabel("Time (s)"); ax.set_title("Sensitivity: Elevators vs Service Level")
    ax.legend(fontsize=7.5); ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    ts=sim.get("time_series",[])
    ax2=axes[1]
    if ts:
        times=[d["time_s"] for d in ts]; aw=[d["avg_wait_s"] for d in ts]; pw=[d["p95_wait_s"] for d in ts]
        ax2.fill_between(times,aw,pw,alpha=0.15,color=BC)
        ax2.plot(times,aw,color=BC,linewidth=2,label="Avg Wait (s)")
        ax2.plot(times,pw,color=AC,linewidth=1.5,linestyle="--",label="P95 Wait (s)")
        ax2.axhline(cfg.target_awt_s,color=DC,linestyle=":",linewidth=1.5,label=f"Target {cfg.target_awt_s}s")
        ax2.set_xlabel("Sim Time (s)"); ax2.set_ylabel("Wait Time (s)"); ax2.set_title("Simulated Wait Time")
        ax2.legend(fontsize=8)
    plt.tight_layout()
    p=os.path.join(outdir,"chart_service.png"); plt.savefig(p,dpi=150,bbox_inches="tight"); plt.close(); paths.append(p)

    # ── Chart 3: Traffic flow + utilisation ──
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=False)
    fig.suptitle("Construction Site Traffic Profile",fontsize=13,fontweight="bold",color=BC,y=1.01)
    if ts:
        tm=[d["time_s"]/60 for d in ts]; co=[d["completed"] for d in ts]
        wa=[d["waiting"] for d in ts];   ut=[d["util_pct"]   for d in ts]
        ax=axes[0]
        ax.stackplot(tm,wa,co,labels=["Queue","Completed"],colors=[DC,GC],alpha=0.7)
        ax.set_ylabel("Passengers"); ax.set_title("Passenger Flow"); ax.legend(loc="upper left",fontsize=8)
        ax2=axes[1]
        ax2.fill_between(tm,ut,alpha=0.45,color=BC)
        ax2.plot(tm,ut,color=BC,linewidth=2)
        ax2.axhline(80,color=WC,linestyle="--",linewidth=1.2,label="80% High Load")
        ax2.axhline(100,color=DC,linestyle="--",linewidth=1.2,label="100% Full")
        ax2.set_xlabel("Time (min)"); ax2.set_ylabel("Utilisation (%)"); ax2.set_title("Avg Elevator Utilisation")
        ax2.set_ylim(0,115); ax2.legend(fontsize=8)
    plt.tight_layout()
    p=os.path.join(outdir,"chart_traffic.png"); plt.savefig(p,dpi=150,bbox_inches="tight"); plt.close(); paths.append(p)

    # ── Chart 4: Building schematic ──
    fig,ax=plt.subplots(figsize=(8,10))
    ax.set_xlim(0,10); ax.set_ylim(0,cfg.building.total_floors+2)
    ax.set_facecolor("#f0f4f8"); ax.axis("off")
    ax.set_title("Building Elevator Schematic",fontsize=13,fontweight="bold",color=BC,pad=12)
    N=cfg.building.total_floors; nl=len(cfg.elevators)
    sw=1.2; sg=0.4; tw=nl*sw+(nl-1)*sg; sx=(10-tw)/2
    ax.add_patch(FancyBboxPatch((sx-0.5,0.4),tw+1,N+0.7,
        boxstyle="round,pad=0.1",linewidth=2,edgecolor=BC,facecolor="#dde8f0",alpha=0.25))
    for f in range(1,N+1):
        ax.axhline(f,xmin=(sx-0.2)/10,xmax=(sx+tw+0.2)/10,color="#adb5bd",linewidth=0.5,linestyle=":")
        ax.text(sx-0.8,f+0.5,f"F{f:02d}",fontsize=7,va="center",color="#495057")
    for i,elevator in enumerate(cfg.elevators):
        lx=sx+i*(sw+sg)
        ax.add_patch(FancyBboxPatch((lx,0.5),sw,N,
            boxstyle="square,pad=0",linewidth=1.5,edgecolor=BC,facecolor="white",alpha=0.85))
        ax.add_patch(FancyBboxPatch((lx+0.1,0.65),sw-0.2,0.75,
            boxstyle="round,pad=0.04",linewidth=1.5,edgecolor=AC,facecolor=AC,alpha=0.9))
        ax.text(lx+sw/2,1.02,elevator.name.replace("Elevator", "E"),fontsize=7,
                ha="center",va="center",color="white",fontweight="bold")
        ax.text(lx+sw/2,0.2,f"{elevator.rated_capacity_persons}p · {elevator.rated_speed_mps}m/s",
                fontsize=7,ha="center",va="center",color=BC)
        ax.plot([lx+sw/2,lx+sw/2],[1.4,N+0.2],color="#6c757d",linewidth=0.7,alpha=0.5)
    ax.text(5,N+1.5,f"{N} Floors · {nl} Elevator(s) · {cfg.building.floor_height_m}m/floor · "
            f"{cfg.building.occupied_population} workers",
            ha="center",fontsize=9,color=BC,fontweight="bold")
    p=os.path.join(outdir,"chart_schematic.png"); plt.savefig(p,dpi=150,bbox_inches="tight"); plt.close(); paths.append(p)

    # ── Chart 5: Wait time histogram ──
    completed=sim.get("_completed",[])
    waits=[p.wait_time for p in completed if p.wait_time is not None]
    if len(waits)>=10:
        fig,ax=plt.subplots(figsize=(10,4))
        ax.hist(waits,bins=40,color=BC,alpha=0.75,edgecolor="white",linewidth=0.4)
        ax.axvline(np.mean(waits),color=AC,linewidth=2,linestyle="-",label=f"Mean {np.mean(waits):.1f}s")
        ax.axvline(np.percentile(waits,95),color=DC,linewidth=1.5,linestyle="--",label=f"P95 {np.percentile(waits,95):.1f}s")
        ax.axvline(cfg.target_awt_s,color=GC,linewidth=1.5,linestyle=":",label=f"Target {cfg.target_awt_s}s")
        ax.set_xlabel("Wait Time (seconds)"); ax.set_ylabel("Passengers")
        ax.set_title("Passenger Wait Time Distribution",fontsize=12,fontweight="bold",color=BC)
        ax.legend(fontsize=9)
        plt.tight_layout()
        p=os.path.join(outdir,"chart_histogram.png"); plt.savefig(p,dpi=150,bbox_inches="tight"); plt.close(); paths.append(p)

    return paths


# ─────────────────────────────────────────────────────────────
# PDF REPORT
# ─────────────────────────────────────────────────────────────

def _hm(h):
    hh=int(h); mm=int((h-hh)*60); return f"{hh:02d}:{mm:02d}"

def _tbl(story, data, cws=None, extras=None):
    nc=len(data[0]); tot=16*cm
    if cws is None: cws=[tot/nc]*nc
    t=Table(data,colWidths=cws)
    st=[
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTNAME",(0,1),(-1,-1),"Helvetica"),
        ("FONTSIZE",(0,0),(-1,-1),8.5),
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor(BC)),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f8f9fa"),colors.white]),
        ("GRID",(0,0),(-1,-1),0.3,colors.lightgrey),
        ("LEFTPADDING",(0,0),(-1,-1),7),
        ("RIGHTPADDING",(0,0),(-1,-1),7),
        ("TOPPADDING",(0,0),(-1,-1),5),
        ("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("ALIGN",(1,1),(-1,-1),"CENTER"),
    ]
    if extras: st.extend(extras)
    t.setStyle(TableStyle(st)); story.append(t); story.append(Spacer(1,0.2*cm))

def build_pdf(cfg, ae_result, sim_result, chart_paths, out_path):
    doc=SimpleDocTemplate(out_path,pagesize=A4,
                          leftMargin=2*cm,rightMargin=2*cm,topMargin=2*cm,bottomMargin=2*cm)
    ST={
        "h1":  ParagraphStyle("h1", fontSize=16,textColor=colors.HexColor(BC),
                              spaceAfter=5,spaceBefore=8,fontName="Helvetica-Bold"),
        "h2":  ParagraphStyle("h2", fontSize=11,textColor=colors.HexColor(BC),
                              spaceAfter=3,spaceBefore=7,fontName="Helvetica-Bold"),
        "body":ParagraphStyle("body",fontSize=9,spaceAfter=3,fontName="Helvetica"),
        "sm":  ParagraphStyle("sm",  fontSize=7.5,textColor=colors.grey,fontName="Helvetica"),
        "cov": ParagraphStyle("cov", fontSize=24, leading=28, textColor=colors.HexColor(BC),
                              fontName="Helvetica-Bold",spaceAfter=6),
        "sub": ParagraphStyle("sub", fontSize=12,textColor=colors.HexColor(AC),
                              fontName="Helvetica-Bold"),
    }
    def hr(): return HRFlowable(width="100%",thickness=1,color=colors.HexColor(BC),spaceAfter=6)
    def hrl():return HRFlowable(width="100%",thickness=0.4,color=colors.lightgrey,spaceAfter=4)

    grp=ae_result["group"]; reqs=ae_result["requirements"]; sim=sim_result
    story=[]

    # COVER
    story+=[Spacer(1,1.5*cm),
            Paragraph("CONSTRUCTION SITE",ST["sub"]),
            Paragraph("Passenger Elevator Traffic<br/>Analysis Report",ST["cov"]),hr(),Spacer(1,0.3*cm)]
    cdata=[
        ["Project",    cfg.project_name],
        ["Reference",  cfg.project_ref],
        ["Prepared By",cfg.prepared_by],
        ["Date",       cfg.date or datetime.now().strftime("%d %B %Y")],
        ["Building",   f"{cfg.building.total_floors} floors @ {cfg.building.floor_height_m}m/floor"],
        ["Population", f"{cfg.building.occupied_population} workers"],
        ["Elevators",      f"{len(cfg.elevators)} passenger elevator(s)"],
        ["Algorithm",  cfg.algorithm.upper()],
    ]
    ct=Table(cdata,colWidths=[4.5*cm,11*cm])
    ct.setStyle(TableStyle([
        ("FONTNAME",(0,0),(-1,-1),"Helvetica"),("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),9),("TEXTCOLOR",(0,0),(0,-1),colors.HexColor(BC)),
        ("ROWBACKGROUNDS",(0,0),(-1,-1),[colors.HexColor("#f8f9fa"),colors.white]),
        ("GRID",(0,0),(-1,-1),0.4,colors.lightgrey),
        ("LEFTPADDING",(0,0),(-1,-1),8),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    story+=[ct,Spacer(1,0.5*cm)]

    # Compliance box
    story.append(Paragraph("Compliance Summary",ST["h2"]))
    chdr=[["Parameter","Calculated","Target","Status"]]
    crow=[
        ["Avg Waiting Time (AWT)",    f"{grp['awt_s']} s",         f"≤ {cfg.target_awt_s} s",     "✓ PASS" if reqs["meets_awt_target"]      else "✗ FAIL"],
        ["Handling Capacity (5-min)", f"{grp['hc_percentage']} %",  f"≥ {cfg.target_hc_pct} %",   "✓ PASS" if reqs["meets_hc_target"]       else "✗ FAIL"],
        ["Interval (INT)",            f"{grp['interval_s']} s",     f"≤ {cfg.target_interval_s} s","✓ PASS" if reqs["meets_interval_target"] else "✗ FAIL"],
    ]
    ex=[]
    for i,r in enumerate(crow,1):
        bg=colors.HexColor("#d4edda") if "PASS" in r[3] else colors.HexColor("#f8d7da")
        tc=colors.HexColor(GC)        if "PASS" in r[3] else colors.HexColor(DC)
        ex+=[ ("BACKGROUND",(0,i),(-1,i),bg), ("TEXTCOLOR",(3,i),(3,i),tc), ("FONTNAME",(3,i),(3,i),"Helvetica-Bold") ]
    _tbl(story,chdr+crow,cws=[6*cm,3.5*cm,3.5*cm,3*cm],extras=ex)
    story.append(PageBreak())

    # S1 Specs
    story+=[Paragraph("1. Building & Elevator Specifications",ST["h1"]),hr()]
    story.append(Paragraph("1.1 Building Parameters",ST["h2"]))
    _tbl(story,[["Parameter","Value"],
        ["Total Floors",str(cfg.building.total_floors)],
        ["Floor Height",f"{cfg.building.floor_height_m} m"],
        ["Total Rise",f"{(cfg.building.total_floors-1)*cfg.building.floor_height_m:.1f} m"],
        ["Site Population",f"{cfg.building.occupied_population} workers"],
        ["Shifts Modelled",str(len(cfg.shifts))],
    ])
    story.append(Paragraph("1.2 Elevator Specifications",ST["h2"]))
    lh=["Parameter"]+[l.name for l in cfg.elevators]
    lr=[
        ["Rated Capacity (persons)"]+[str(l.rated_capacity_persons) for l in cfg.elevators],
        ["Rated Capacity (kg)"]     +[str(l.rated_capacity_kg)      for l in cfg.elevators],
        ["Rated Speed (m/s)"]       +[str(l.rated_speed_mps)        for l in cfg.elevators],
        ["Door Open/Close (s)"]     +[f"{l.door_open_time_s}/{l.door_close_time_s}" for l in cfg.elevators],
        ["Loading Factor"]          +[f"{l.loading_factor*100:.0f}%" for l in cfg.elevators],
        ["Effective Pax/Trip"]      +[str(round(l.rated_capacity_persons*l.loading_factor)) for l in cfg.elevators],
    ]
    _tbl(story,[lh]+lr)
    story.append(Paragraph("1.3 Shift Schedule",ST["h2"]))
    _tbl(story,[["Shift","Start","End","Workers","Break","Break Dur"]]+[
        [s.name,_hm(s.start_hour),_hm(s.end_hour),str(s.workers),_hm(s.break_hour),f"{s.break_duration_min:.0f} min"]
        for s in cfg.shifts])

    # S2 Analytical
    story+=[Paragraph("2. Analytical Calculations (CIBSE Guide D / ISO 4190-1)",ST["h1"]),hr()]
    story.append(Paragraph("2.1 Round Trip Time (RTT)",ST["h2"]))
    story.append(Paragraph(
        "RTT is the core design parameter: time for a car to depart lobby, complete all stops, and return.",ST["body"]))
    rh=["Parameter"]+[d["elevator_name"] for d in ae_result["individual"]]
    rr=[
        ["RTT (s)"]                  +[str(d["rtt_s"])                  for d in ae_result["individual"]],
        ["RTT (min)"]                +[str(d["rtt_min"])                 for d in ae_result["individual"]],
        ["Probable Stops (S)"]       +[str(d["probable_stops"])          for d in ae_result["individual"]],
        ["Highest Reversal Floor (H)"]+[str(d["highest_reversal_floor"]) for d in ae_result["individual"]],
        ["Passengers/Trip (P)"]      +[str(d["passengers_per_trip"])     for d in ae_result["individual"]],
        ["Travel Up (s)"]            +[str(d["t_travel_up_s"])           for d in ae_result["individual"]],
        ["Travel Down (s)"]          +[str(d["t_travel_down_s"])         for d in ae_result["individual"]],
        ["Door Times (s)"]           +[str(d["t_doors_s"])               for d in ae_result["individual"]],
        ["Pax Transfer (s)"]         +[str(d["t_passengers_s"])          for d in ae_result["individual"]],
        ["Single Floor Time (s)"]    +[str(d["single_floor_time_s"])     for d in ae_result["individual"]],
    ]
    _tbl(story,[rh]+rr)
    story.append(Paragraph("2.2 Group Performance",ST["h2"]))
    gh=[["Metric","Value","Target","Status"]]
    gr=[
        ["Elevators",           str(grp["n_elevators"]),           "—","—"],
        ["Avg RTT",         f"{grp['avg_rtt_s']} s",       "—","—"],
        ["Interval (INT)",  f"{grp['interval_s']} s",      f"≤ {cfg.target_interval_s} s","✓ PASS" if reqs["meets_interval_target"] else "✗ FAIL"],
        ["AWT (est.)",      f"{grp['awt_s']} s",           f"≤ {cfg.target_awt_s} s",    "✓ PASS" if reqs["meets_awt_target"] else "✗ FAIL"],
        ["HC (5-min)",      f"{grp['hc_percentage']} %",   f"≥ {cfg.target_hc_pct} %",   "✓ PASS" if reqs["meets_hc_target"] else "✗ FAIL"],
        ["HC Persons",      f"{grp['hc_persons_5min']} pax","—","—"],
        ["Trips/5-min",     str(grp["trips_per_5min"]),    "—","—"],
    ]
    ex2=[]
    for i,r in enumerate(gr,1):
        if "PASS" in r[3]: ex2+=[ ("TEXTCOLOR",(3,i),(3,i),colors.HexColor(GC)), ("FONTNAME",(3,i),(3,i),"Helvetica-Bold") ]
        elif "FAIL" in r[3]: ex2+=[ ("TEXTCOLOR",(3,i),(3,i),colors.HexColor(DC)), ("FONTNAME",(3,i),(3,i),"Helvetica-Bold") ]
    _tbl(story,gh+gr,extras=ex2)
    story.append(Paragraph("2.3 Elevator Count Recommendation",ST["h2"]))
    _tbl(story,[["Criterion","Min. Elevators Required"],
        ["To meet AWT target",    str(reqs["recommended_elevators_for_awt"])],
        ["To meet HC% target",    str(reqs["recommended_elevators_for_hc"])],
        ["Currently configured",  str(len(cfg.elevators))],
    ])
    if chart_paths: story+=[Spacer(1,0.3*cm),RLImage(chart_paths[0],width=16*cm,height=6*cm)]
    story.append(PageBreak())

    # S3 Simulation
    story+=[Paragraph("3. Discrete-Event Simulation Results",ST["h1"]),hr()]
    story.append(Paragraph(
        f"Poisson arrival model, construction surge patterns, {cfg.simulation_duration_min} min run, "
        f"algorithm: {cfg.algorithm.upper()}.",ST["body"]))
    story.append(Paragraph("3.1 Passenger Statistics",ST["h2"]))
    _tbl(story,[["Metric","Value"],
        ["Total Arrivals",    str(sim["total_arrived"])],
        ["Completed Trips",   str(sim["total_completed"])],
        ["Stranded",          str(sim["total_stranded"])],
        ["Service Rate",      f"{sim['total_completed']/max(1,sim['total_arrived'])*100:.1f}%"],
    ])
    story.append(Paragraph("3.2 Wait & Travel Time Statistics",ST["h2"]))
    wt=sim["wait_time"]; tt=sim["travel_time"]
    _tbl(story,[["Statistic","Wait (s)","Travel (s)"],
        ["Mean",     str(wt["mean"]),  str(tt["mean"])],
        ["Median",   str(wt["p50"]),   str(tt["p50"])],
        ["P95",      str(wt["p95"]),   str(tt["p95"])],
        ["P99",      str(wt["p99"]),   str(tt["p99"])],
        ["Max",      str(wt["max"]),   str(tt["max"])],
    ])
    story.append(Paragraph("3.3 Individual Elevator Performance",ST["h2"]))
    _tbl(story,[["Elevator","Trips","Stops","Distance (m)","Utilisation"]]+[
        [l["name"],str(l["trips"]),str(l["stops"]),str(l["distance_m"]),f"{l['avg_util_pct']:.1f}%"]
        for l in sim["elevator_stats"]])
    if len(chart_paths)>1: story+=[Spacer(1,0.2*cm),RLImage(chart_paths[1],width=16*cm,height=5.2*cm)]
    story.append(PageBreak())

    # S4 Traffic
    story+=[Paragraph("4. Traffic Flow Analysis",ST["h1"]),hr()]
    if len(chart_paths)>2: story.append(RLImage(chart_paths[2],width=16*cm,height=9*cm))
    story+=[Spacer(1,0.3*cm),Paragraph("4.1 Traffic Patterns Modelled",ST["h2"])]
    _tbl(story,[["Period","Mode","Rate Factor","Description"],
        ["Shift start 0–5 min",    "Up-Peak",    "8.0×","Workers → all floors"],
        ["Mid-shift",              "Inter-floor", "0.3×","Normal movement"],
        ["Pre-break (−5 min)",     "Down-Peak",  "5.0×","Workers → ground"],
        ["Post-break return",      "Up-Peak",    "4.0×","Workers returning"],
        ["End-of-shift (−10 min)","Down-Peak",   "7.0×","All workers exiting"],
    ])

    # S5 Schematic
    if len(chart_paths)>3:
        story+=[PageBreak(),Paragraph("5. Elevator Arrangement Schematic",ST["h1"]),hr(),
                RLImage(chart_paths[3],width=10*cm,height=12.5*cm)]

    # S6 Wait histogram
    if len(chart_paths)>4:
        story+=[PageBreak(),Paragraph("6. Wait Time Distribution",ST["h1"]),hr(),
                RLImage(chart_paths[4],width=16*cm,height=6*cm)]

    # S7 Recommendations
    story+=[PageBreak(),Paragraph("7. Summary & Recommendations",ST["h1"]),hr()]
    ok=reqs["meets_awt_target"] and reqs["meets_hc_target"] and reqs["meets_interval_target"]
    vc=GC if ok else DC
    verdict="COMPLIANT" if ok else "NON-COMPLIANT — ACTION REQUIRED"
    story.append(Paragraph(f"Overall: <font color='{vc}'><b>{verdict}</b></font>",ST["body"]))
    story.append(Spacer(1,0.3*cm))
    recs=[]
    if not reqs["meets_awt_target"]:
        recs.append(f"• AWT {grp['awt_s']}s exceeds target {cfg.target_awt_s}s. "
                    f"Recommend ≥ {reqs['recommended_elevators_for_awt']} elevators or higher speed.")
    if not reqs["meets_hc_target"]:
        recs.append(f"• HC {grp['hc_percentage']}% below target {cfg.target_hc_pct}%. "
                    f"Recommend ≥ {reqs['recommended_elevators_for_hc']} elevators.")
    if not reqs["meets_interval_target"]:
        recs.append(f"• Interval {grp['interval_s']}s exceeds target {cfg.target_interval_s}s.")
    if sim["total_stranded"]>0:
        recs.append(f"• {sim['total_stranded']} passengers unserved in {cfg.simulation_duration_min} min. "
                    f"Review shift overlap or add capacity.")
    if wt["p95"]>cfg.target_awt_s*2:
        recs.append(f"• P95 wait {wt['p95']}s is very high. Consider staggering shift start times.")
    if not recs:
        recs=["• All targets met. Configuration is adequate for modelled traffic.",
              "• Re-run analysis at each construction phase change.",
              "• Review when floor population exceeds current estimates."]
    for r in recs: story+=[Paragraph(r,ST["body"]),Spacer(1,0.12*cm)]
    story+=[Spacer(1,0.5*cm),hrl(),
            Paragraph(f"ElevatorSim v1.0  ·  {datetime.now().strftime('%d %B %Y %H:%M')}  ·  CIBSE Guide D / ISO 4190-1",ST["sm"])]
    doc.build(story)
    print(f"  ✓ PDF saved: {out_path}")


# ─────────────────────────────────────────────────────────────
# CONFIG I/O
# ─────────────────────────────────────────────────────────────

def load_config(path):
    with open(path) as f: raw=json.load(f)
    cfg=SimConfig()
    for k in ("project_name","project_ref","prepared_by","date","algorithm",
              "simulation_duration_min","random_seed","target_awt_s",
              "target_hc_pct","target_interval_s","output_dir","report_filename"):
        if k in raw: setattr(cfg,k,raw[k])
    if "building" in raw:
        b=raw["building"]
        cfg.building=BuildingSpec(**{k:b[k] for k in b if k in BuildingSpec.__dataclass_fields__})
    if "elevators" in raw:
        cfg.elevators=[ElevatorSpec(**{k:v[k] for k in v if k in ElevatorSpec.__dataclass_fields__}) for v in raw["elevators"]]
    if "shifts" in raw:
        cfg.shifts=[ShiftSpec(**{k:v[k] for k in v if k in ShiftSpec.__dataclass_fields__}) for v in raw["shifts"]]
    return cfg

def export_config(cfg,path):
    d={**{k:getattr(cfg,k) for k in ("project_name","project_ref","prepared_by","date",
         "algorithm","simulation_duration_min","random_seed","target_awt_s",
         "target_hc_pct","target_interval_s","output_dir","report_filename")},
       "building":asdict(cfg.building),
       "elevators":[asdict(l) for l in cfg.elevators],
       "shifts":[asdict(s) for s in cfg.shifts]}
    with open(path,"w") as f: json.dump(d,f,indent=2)
    print(f"  ✓ Config exported: {path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def run(cfg: SimConfig):
    print(f"\n{'='*60}")
    print(f"  CONSTRUCTION LIFT TRAFFIC ANALYSIS")
    print(f"  {cfg.project_name}  ·  {cfg.project_ref}")
    print(f"{'='*60}")
    os.makedirs(cfg.output_dir,exist_ok=True)

    print("\n[1/4] Analytical calculations (CIBSE Guide D)...")
    ae=AnalyticalEngine(cfg); ae_result=ae.analyse_group()
    g=ae_result["group"]; r=ae_result["requirements"]
    print(f"       RTT      : {g['avg_rtt_s']} s")
    print(f"       Interval : {g['interval_s']} s  (target ≤ {cfg.target_interval_s}s)  {'✓' if r['meets_interval_target'] else '✗'}")
    print(f"       AWT      : {g['awt_s']} s  (target ≤ {cfg.target_awt_s}s)           {'✓' if r['meets_awt_target'] else '✗'}")
    print(f"       HC       : {g['hc_percentage']} %  (target ≥ {cfg.target_hc_pct}%)            {'✓' if r['meets_hc_target'] else '✗'}")

    print(f"\n[2/4] Discrete-event simulation ({cfg.simulation_duration_min} min)...")
    sim=DiscreteEventSim(cfg,ae); sim_result=sim.run()
    print(f"       Arrivals : {sim_result['total_arrived']}")
    print(f"       Completed: {sim_result['total_completed']}")
    print(f"       Avg Wait : {sim_result['wait_time']['mean']} s  (P95: {sim_result['wait_time']['p95']} s)")

    print("\n[3/4] Generating charts...")
    chart_paths=make_charts(ae_result,sim_result,cfg,cfg.output_dir)
    print(f"       {len(chart_paths)} charts saved")

    print("\n[4/4] Building PDF report...")
    pdf_path=os.path.join(cfg.output_dir,cfg.report_filename)
    build_pdf(cfg,ae_result,sim_result,chart_paths,pdf_path)

    print(f"\n{'─'*60}")
    print(f"  OUTPUT : {os.path.abspath(cfg.output_dir)}/")
    print(f"  REPORT : {os.path.abspath(pdf_path)}")
    ok=r["meets_awt_target"] and r["meets_hc_target"] and r["meets_interval_target"]
    print(f"\n  {'✓  ALL TARGETS MET' if ok else '✗  REVIEW REQUIRED — see report recommendations'}\n")
    return pdf_path, ae_result, sim_result

def main():
    parser=argparse.ArgumentParser(description="Construction Passenger Elevator Traffic Analyser")
    parser.add_argument("--config",type=str,help="JSON config file path")
    parser.add_argument("--export-config",type=str,nargs="?",const="elevator_sim_config.json",
                        help="Export default config to JSON")
    args=parser.parse_args()
    if args.export_config:
        export_config(SimConfig(),args.export_config); return
    cfg=load_config(args.config) if args.config else SimConfig()
    run(cfg)

if __name__=="__main__":
    main()