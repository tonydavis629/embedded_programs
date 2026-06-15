import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from embedded_programs.compiled_models.physics.physics import (
    EQ_V_UAT,
    EQ_S_UAT,
    EQ_FMA,
    EQ_PMV,
    EQ_WFD,
    EQ_PWT,
    EQ_QMCDT,
    EQ_QML,
    EQ_VIR,
    EQ_PVI,
    EQ_BUOYANCY,
    EQ_HYDROSTATIC,
    EQ_THIN_LENS,
    EQ_MALUS,
    EQ_DOUBLE_SLIT,
    ALL_EQ_TYPES,
    physics_ground_truth,
    physics_ground_truth_sci,
    SCI_EQ_TYPES,
    MAX_MANTISSA_DIGITS,
    MAX_EXPONENT_DIGITS,
    EXPONENT_SIGN,
    SCI_DIGITS_PER_GROUP,
    SCI_MAX_INPUT_GROUPS,
    SCI_INPUT_POS_SIZE,
    SCI_OUT_WIDTH,
    SCI_OUT_MANTISSA,
    SCI_OUT_EXPONENT,
    OUT_WIDTH,
    MAX_INPUT_GROUPS,
    MAX_DIGITS_PER_GROUP,
    EXPONENT_ABACUS_OFFSET,
)
from embedded_programs.constants import DTYPE, SEQ_LEN
from embedded_programs.data.language import LanguageBatchSource
from embedded_programs.embeddings.abacus import compute_abacus_positions

V_UAT_TRAIN = (
    ("An object starts at ", " m/s and accelerates at ", " m/s^2 for ", " s. Final velocity: ", " m/s."),
    ("Starting velocity ", " m/s, acceleration ", " m/s^2, time ", " s. v = ", " m/s."),
    ("v0 = ", ", a = ", ", t = ", ". v = ", "."),
    ("With initial speed ", " and acceleration ", " over ", " seconds, velocity becomes ", "."),
    ("Object: ", " m/s + ", " m/s^2 * ", " s = ", " m/s."),
    ("A particle at ", " m/s accelerates at ", " m/s^2 for ", " s reaching ", " m/s."),
    ("Velocity: initial ", " plus ", " times ", " equals ", "."),
    ("", " + ", " * ", " = ", ""),
    ("The body has initial velocity ", " m/s. Under constant acceleration ", " m/s^2 for ", " s it reaches ", " m/s."),
    ("Given u=", " m/s, a=", " m/s^2, t=", " s, final velocity v=", " m/s."),
    ("A train traveling at ", " m/s gains ", " m/s^2 over ", " s. Speed is now ", " m/s."),
    ("Kinematics: starting at ", " with acceleration ", " for duration ", ", velocity ", "."),
    ("Velocity after acceleration: ", " m/s initial, ", " m/s^2 for ", " s gives ", " m/s."),
    ("From rest at ", " m/s, accelerating at ", " for ", " seconds yields ", " m/s."),
    ("Motion equation: ", " + ", " * ", " evaluates to ", "."),
    ("A projectile launched at ", " m/s with acceleration ", " m/s^2 after ", " s has velocity ", " m/s."),
    ("Speed calculation: initial ", " m/s, rate ", " m/s^2, time ", " s, result ", " m/s."),
    ("The final speed given ", " m/s start and ", " m/s^2 over ", " s is ", " m/s."),
    ("Accelerating from ", " by ", " m/s^2 for ", " s: final velocity is ", "."),
    ("Physics: u=", ", a=", ", t=", ". Find v=", "."),
)

V_UAT_NOVEL = (
    ("What velocity from ", " m/s with ", " m/s^2 after ", " seconds? ", " m/s."),
    ("Calculate: initial ", " m/s plus ", " m/s^2 times ", " s equals ", " m/s."),
    ("A car at ", " mph accelerates at ", " for ", " hours reaching ", " mph."),
    ("A rocket at ", " m/s fires engines producing ", " m/s^2 . After ", " s speed is ", " m/s ."),
    ("An athlete runs at ", " m/s then speeds up by ", " m/s^2 for ", " s reaching ", " m/s."),
    ("Bike going ", " m/s pedals harder at ", " m/s^2 for ", " seconds: ", " m/s."),
    ("Submarine at ", " knots accelerates at ", " for ", " s to get ", " knots."),
    ("Determine: start=", " accel=", " time=", " end=", "."),
    ("After ", " m/s and ", " m/s^2 for ", " seconds the object moves at ", " m/s."),
    ("A bullet at ", " m/s is boosted by ", " m/s^2 for ", " s to ", " m/s."),
    ("Aircraft at ", " m/s increases speed at ", " m/s^2 . In ", " s it flies at ", " m/s ."),
    ("Skateboard: ", " m/s plus ", " m/s^2 times ", " s makes ", " m/s."),
)

S_UAT_TRAIN = (
    ("An object at ", " m/s accelerates at ", " m/s^2 for ", " s. Displacement: ", " m."),
    ("Starting velocity ", " m/s, acceleration ", " m/s^2, time ", " s. Distance: ", " m."),
    ("v0 = ", ", a = ", ", t = ", ". s = ", "."),
    ("How far does ", " m/s travel with ", " m/s^2 in ", " seconds? ", " meters."),
    ("Displacement: ", " m/s initial, ", " m/s^2, ", " s. Result: ", " m."),
    ("", " m/s + ", " m/s^2 for ", " s -> distance ", " m."),
    ("A body at ", " m/s under ", " m/s^2 for ", " s covers ", " m."),
    ("Distance with initial velocity ", " m/s, accel ", " m/s^2, time ", " s: ", " m."),
    ("Given u=", " a=", " t=", " the displacement s=", "."),
    ("Projectile at ", " m/s with ", " m/s^2 over ", " s travels ", " m."),
    ("The distance after ", " m/s and ", " m/s^2 in ", " seconds is ", " meters."),
    ("Motion: velocity ", " m/s, acceleration ", " m/s^2, duration ", " s. Displacement: ", " m."),
    ("Object moves ", " m/s initially, gains ", " m/s^2 for ", " s. Total displacement is ", " m."),
    ("Kinematics: initial speed ", ", acceleration ", ", time ", ". Distance = ", "."),
    ("Under constant acceleration: u=", " a=", " t=", " gives s=", " m."),
    ("Traveling at ", " m/s and accelerating at ", " for ", " seconds: displacement ", " m."),
    ("Calculate displacement: ", " m/s start, ", " m/s^2 accel, ", " s duration = ", " m."),
    ("A vehicle at ", " m/s with ", " m/s^2 covers ", " s worth of distance: ", " meters."),
)

S_UAT_NOVEL = (
    ("Find displacement at ", " m/s with ", " m/s^2 after ", " s. Answer: ", " m."),
    ("Distance traveled: ", " m/s start, ", " m/s^2, ", " s = ", " meters."),
    ("A car at ", " m/s accelerates at ", " m/s^2 for ", " s . How far? ", " m ."),
    ("A drone at ", " m/s then ", " m/s^2 for ", " s traveled ", " m ."),
    ("Ball rolling at ", " m/s picks up ", " m/s^2 for ", " s. Goes ", " m."),
    ("Spacecraft at ", " m/s boosts at ", " m/s^2 for ", " s covering ", " m."),
    ("Runner at ", " m/s sprints with ", " m/s^2 for ", " s over ", " m."),
    ("How far from ", " m/s at ", " m/s^2 in ", " s? ", " meters."),
    ("Compute: u=", " a=", " t=", " s=", "."),
    ("Boat at ", " m/s engines at ", " m/s^2 for ", " s: distance ", " m."),
    ("Bicycle at ", " m/s pedaling at ", " m/s^2 for ", " s goes ", " m ."),
    ("A skier at ", " m/s accelerating at ", " over ", " s slides ", " m ."),
)

FMA_TRAIN = (
    ("A ", " kg object accelerates at ", " m/s^2. The force is ", " N."),
    ("Force: mass ", " kg, acceleration ", " m/s^2. Force: ", " N."),
    ("Force F = ", " * ", " = ", " N."),
    ("An object of mass ", " kg has acceleration ", " m/s^2. F = ", " newtons."),
    ("What force on ", " kg at ", " m/s^2? ", " N."),
    ("Newton's law: ", " kg * ", " m/s^2 = ", " N."),
    ("The net force on a ", " kg body with acceleration ", " m/s^2 is ", " N."),
    ("F = ma: m=", " a=", " so F=", "."),
    ("A block of ", " kg accelerates at ", " m/s^2. Force = ", " newtons."),
    ("Pushing a ", " kg crate at ", " m/s^2 requires ", " N."),
    ("Mass ", " kg, acceleration ", " m/s^2. Net force: ", " N."),
    ("If m=", " and a=", " then F=", " N."),
    ("", " kg at ", " m/s^2 needs force ", "."),
    ("Applied force: ", " kg object, ", " m/s^2 acceleration, equals ", " N."),
    ("Physics problem: mass ", " kg * accel ", " m/s^2 = force ", " N."),
    ("How many newtons for ", " kg and ", " m/s^2? ", "."),
    ("Weight times acceleration: ", " times ", " is ", " newtons."),
    ("A sled of ", " kg pulled at ", " m/s^2 feels ", " N of force."),
)

FMA_NOVEL = (
    ("Calculate the force on a ", " kg mass accelerating at ", " m/s^2: ", " N."),
    ("A ", " kg ball accelerates at ", " m/s^2 . Force is ", " N ."),
    ("Newton's second law: m=", " a=", " gives F=", " N."),
    ("Force from mass ", " and acceleration ", " equals ", " N."),
    ("A wagon of ", " kg speeds up at ", " m/s^2. Force needed: ", " N."),
    ("Determine: ", " kg * ", " m/s^2 = ", " newtons."),
    ("For ", " kg at ", " m/s^2 the force measures ", " N."),
    ("A truck weighing ", " kg gains ", " m/s^2. Thrust: ", " N."),
    ("Compute force: mass=", " accel=", " result=", "."),
    ("Object (", " kg) at (", " m/s^2) experiences (", " N)."),
    ("F equals ", " times ", " which is ", " newtons."),
    ("A ", " kg drone accelerates ", " m/s^2 needing ", " N ."),
)

PMV_TRAIN = (
    ("A ", " kg object moves at ", " m/s. Momentum: ", " kg*m/s."),
    ("Momentum: mass ", " kg, velocity ", " m/s. p = ", " kg*m/s."),
    ("Momentum p = ", " * ", " = ", " kg*m/s."),
    ("An object of mass ", " at speed ", " has momentum ", " kg m/s."),
    ("What momentum for ", " kg at ", " m/s? ", " kg*m/s."),
    ("Momentum: ", " kg * ", " m/s = ", " kg*m/s."),
    ("The momentum of a ", " kg body at ", " m/s is ", " kg*m/s."),
    ("p = mv: m=", " v=", " gives p=", "."),
    ("A ", " kg projectile at ", " m/s has momentum ", " kg*m/s."),
    ("Find momentum: ", " kg, ", " m/s. Answer: ", " kg*m/s."),
    ("Linear momentum: mass ", " and velocity ", " yield ", " kg*m/s."),
    ("", " kg moving ", " m/s carries momentum ", "."),
    ("If mass is ", " kg and speed is ", " m/s, momentum = ", " kg m/s."),
    ("Compute p: ", " kg * ", " m/s = ", " kg*m/s."),
    ("A car of ", " kg at ", " m/s has ", " kg*m/s momentum."),
    ("Object: ", " kg, speed: ", " m/s, momentum: ", " kg*m/s."),
    ("Momentum calculation: ", " times ", " gives ", "."),
    ("A ", " kg hockey puck at ", " m/s: p = ", " kg*m/s."),
)

PMV_NOVEL = (
    ("Calculate momentum: ", " kg at ", " m/s gives ", " kg*m/s."),
    ("A ", " kg ball moves at ", " m/s . Momentum is ", " kg*m/s ."),
    ("Momentum of mass ", " velocity ", " equals ", " kg*m/s."),
    ("Momentum: m=", " v=", " p=", " kg*m/s."),
    ("A bowling ball (", " kg) rolls at ", " m/s. p = ", " kg*m/s."),
    ("Freight car: ", " kg at ", " m/s means momentum ", " kg*m/s."),
    ("What is ", " kg times ", " m/s? ", " kg*m/s."),
    ("Determine momentum: ", " kg, ", " m/s -> ", "."),
    ("A ", " kg satellite at ", " m/s has p=", " kg*m/s ."),
    ("Product of mass ", " and velocity ", " is ", " kg*m/s."),
    ("A stone of ", " kg thrown at ", " m/s carries ", " kg*m/s."),
    ("Momentum for ", " kg going ", " m/s: ", " kg*m/s."),
)

WFD_TRAIN = (
    ("A force of ", " N moves an object ", " m. Work: ", " J."),
    ("Force ", " N, displacement ", " m. W = ", " J."),
    ("W = ", " * ", " = ", "."),
    ("", " N applied over ", " m does ", " joules of work."),
    ("Work done: F=", " d=", " W=", "."),
    ("How much work with ", " N over ", " m? ", " J."),
    ("Applying ", " N over a distance of ", " m yields ", " J."),
    ("Work W = F*d = ", " * ", " = ", " joules."),
    ("A ", " N push over ", " m produces ", " J of work."),
    ("Energy from force: ", " N, distance ", " m. W = ", " J."),
    ("The work output is ", " N times ", " m = ", " J."),
    ("Moving with ", " N across ", " m uses ", " joules."),
    ("Force*distance: ", " * ", " = ", "."),
    ("A crane exerts ", " N lifting over ", " m: work = ", " J."),
    ("Mechanical work: force ", " N, displacement ", " m, result ", " J."),
    ("W = Fd: F=", " d=", " so W=", "."),
    ("Work performed: ", " newtons across ", " meters equals ", " joules."),
    ("", " N for ", " m means ", " J of work."),
)

WFD_NOVEL = (
    ("Calculate work: ", " N over ", " m gives ", " J."),
    ("A ", " N force pushes an object ", " m . Work done is ", " J ."),
    ("Work equals force times distance: ", " times ", " is ", "."),
    ("Pushing with ", " N for ", " m requires ", " J."),
    ("A motor applies ", " N over ", " m. Energy: ", " J."),
    ("Lifting with ", " N through ", " m costs ", " joules."),
    ("Determine work: F=", " d=", " W=", "."),
    ("If force is ", " N and distance is ", " m, work = ", " J."),
    ("A ", " N pull across ", " m does ", " J ."),
    ("Output: ", " N * ", " m = ", " J."),
    ("Robot arm: ", " N over ", " m performs ", " J of work."),
    ("Work from ", " newtons and ", " meters: ", " joules."),
)

PWT_TRAIN = (
    ("Work of ", " J in ", " seconds. Power: ", " W."),
    ("W = ", " J, t = ", " s. P = ", " watts."),
    ("P = ", " / ", " = ", "."),
    ("", " joules delivered in ", " s gives power ", " W."),
    ("Power output: W=", " t=", " P=", "."),
    ("How much power from ", " J in ", " s? ", " W."),
    ("A device uses ", " J over ", " s. Power rating: ", " W."),
    ("Power = work / time: ", " / ", " = ", " watts."),
    ("Energy of ", " J expended in ", " s means ", " W."),
    ("The power is ", " joules per ", " second = ", " W."),
    ("Engine work: ", " J in ", " s produces ", " watts."),
    ("P = W/t: W=", " t=", " P=", "."),
    ("If ", " J is done in ", " s the power is ", " W."),
    ("", " J / ", " s = ", " watts."),
    ("Electrical device: ", " J consumed in ", " s = ", " W output."),
    ("Power delivery: work ", " J, duration ", " s, power ", " W."),
    ("A motor converts ", " J in ", " s: ", " watts."),
    ("Work-to-power: ", " J over ", " s yields ", " W."),
)

PWT_NOVEL = (
    ("Calculate power: ", " J over ", " s gives ", " W."),
    ("A machine does ", " J of work in ", " s . Power is ", " watts ."),
    ("Power from ", " J divided by ", " s equals ", " W."),
    ("Energy ", " J per ", " seconds means ", " watts."),
    ("A generator outputs ", " J in ", " s. Rating: ", " W."),
    ("Determine: ", " J / ", " s = ", " watts."),
    ("A pump moves ", " J of energy in ", " s: power ", " W."),
    ("Dividing ", " J by ", " s yields ", " watts."),
    ("Heater: ", " J over ", " s means ", " W ."),
    ("Compute power: work=", " time=", " power=", "."),
    ("A drill uses ", " J in ", " seconds = ", " W ."),
    ("Power rating: ", " joules in ", " seconds is ", " watts."),
)

QMCDT_TRAIN = (
    ("Thermal: mass ", " kg, specific heat ", " J/kgK, temp change ", " K. Q = ", " J."),
    ("Heat Q = ", " * ", " * ", " = ", " J."),
    ("Heat transfer: m=", " c=", " DT=", " Q=", " J."),
    ("Heating ", " kg with specific heat ", " J/kgK over ", " K requires ", " J."),
    ("Thermal energy: ", " kg, ", " J/kgK, ", " K change = ", " J."),
    ("How much heat for ", " kg with specific heat c=", " over ", " K? ", " J."),
    ("Q = mcDT: m=", " c=", " DT=", " so Q=", "."),
    ("A substance of ", " kg with c=", " J/kgK warms ", " K. Energy: ", " J."),
    ("To heat ", " kg (c=", " J/kgK) by ", " K costs ", " J."),
    ("Calorimetry: ", " kg, heat capacity ", ", temperature rise ", " K = ", " J."),
    ("Heat needed: mass ", " kg, specific heat ", ", change ", " K, total ", " J."),
    ("Energy for heating: ", " * ", " * ", " = ", " joules."),
    ("A beaker with ", " kg and c=", " heated by ", " K absorbs ", " J."),
    ("Thermal calculation: ", " kg at ", " J/kgK over ", " degrees gives ", " J."),
    ("Warming ", " kg of material (c=", ") by ", " K uses ", " joules."),
    ("The heat absorbed is ", " kg times ", " J/kgK times ", " K = ", " J."),
    ("", " kg, c=", ", DT=", ": Q=", "."),
    ("Specific heat problem: m=", " c=", " DT=", " answer Q=", " J."),
)

QMCDT_NOVEL = (
    ("Calculate heat transfer: m=", " c=", " DT=", " gives Q=", " J."),
    ("A ", " kg object with specific heat c=", " heats by ", " K . Q = ", " J ."),
    ("Heat transfer: mass ", " specific heat ", " temp ", " yields ", " J."),
    ("Thermal heat: ", " * ", " * ", " = ", " joules."),
    ("Cooking: ", " kg at c=", " heated ", " K needs ", " J."),
    ("Metal block: ", " kg, c=", " J/kgK, heated ", " K. Q = ", " J ."),
    ("Heat input: m=", " c=", " DT=", " result=", "."),
    ("A ", " kg sample absorbs ", " J/kgK * ", " K = ", " joules ."),
    ("Q for ", " kg, specific heat ", ", rise ", " K: ", " J."),
    ("Determine heat: ", " kg with ", " J/kgK over ", " K gives ", " J."),
    ("Water heating: ", " kg c=", " DT=", " requires ", " joules."),
    ("Thermal budget: ", " * ", " * ", " evaluates to ", " J."),
)

QML_TRAIN = (
    ("Mass ", " kg, latent heat ", " J/kg. Q = ", " J."),
    ("Q = ", " * ", " = ", "."),
    ("Latent heat: m=", " L=", " Q=", " J."),
    ("", " kg with L=", " J/kg needs ", " J."),
    ("Phase change: ", " kg at ", " J/kg requires ", " J."),
    ("How much energy for ", " kg at L=", "? ", " J."),
    ("Q = mL: m=", " L=", " gives Q=", "."),
    ("To melt ", " kg with latent heat ", " J/kg costs ", " J."),
    ("Energy for phase change: ", " kg * ", " J/kg = ", " J."),
    ("Latent heat calculation: mass ", " and L=", " yields ", " J."),
    ("A sample of ", " kg changes phase at L=", ". Energy: ", " J."),
    ("", " kg at ", " J/kg phase transition = ", " joules."),
    ("Freezing ", " kg at ", " J/kg releases ", " J."),
    ("Heat of fusion: ", " kg * L=", " = ", " J."),
    ("Vaporizing ", " kg with L=", " J/kg takes ", " J."),
    ("Phase energy: m=", " L=", " total Q=", "."),
    ("The latent heat energy is ", " times ", " = ", " J."),
    ("Boiling: ", " kg needs ", " J/kg for a total of ", " joules."),
)

QML_NOVEL = (
    ("Calculate latent heat: ", " kg at ", " J/kg gives ", " J."),
    ("A ", " kg sample melts with L=", " J/kg . Q = ", " J ."),
    ("Phase transition: mass ", " latent heat ", " equals ", " J."),
    ("Melting ", " kg at L=", " needs ", " joules."),
    ("Ice: ", " kg at L=", " J/kg absorbs ", " J."),
    ("Condensation: ", " kg with ", " J/kg releases ", " J ."),
    ("Energy to evaporate ", " kg (L=", "): ", " J."),
    ("Determine Q: m=", " L=", " answer=", "."),
    ("A ", " kg block at L=", " J/kg: Q=", " J ."),
    ("Product of ", " kg and ", " J/kg is ", " joules."),
    ("Sublimation: ", " kg at ", " J/kg needs ", " J."),
    ("Latent energy: ", " * ", " = ", " J."),
)

VIR_TRAIN = (
    ("Current ", " A, resistance ", " ohm. Voltage: ", " V."),
    ("V = ", " * ", " = ", "."),
    ("Ohm's law: I=", " R=", " V=", " V."),
    ("", " A through ", " ohms gives ", " volts."),
    ("Circuit: I=", " A, R=", " ohm. V=", " V."),
    ("What voltage from ", " A and ", " ohm? ", " V."),
    ("V = IR: I=", " R=", " so V=", "."),
    ("A circuit draws ", " A across ", " ohms. Voltage: ", " V."),
    ("The voltage drop is ", " A * ", " ohm = ", " V."),
    ("Resistance ", " ohm with current ", " A produces ", " volts."),
    ("Electrical: I=", " A, R=", " ohm, V=", " V."),
    ("If current is ", " A and resistance is ", " ohm, voltage = ", " V."),
    ("", " amps flowing through ", " ohms: voltage is ", "."),
    ("Voltage calculation: ", " * ", " = ", " V."),
    ("A wire with ", " A and ", " ohm resistance has ", " V across it."),
    ("How many volts: ", " A, ", " ohm? ", "."),
    ("Potential difference: current ", " A times resistance ", " ohm equals ", " V."),
    ("Circuit analysis: ", " A * ", " ohm = ", " volts."),
)

VIR_NOVEL = (
    ("Calculate voltage: I=", " R=", " gives V=", " V."),
    ("A ", " A current through ", " ohms . Voltage is ", " V ."),
    ("Ohm: current ", " resistance ", " voltage ", "."),
    ("Circuit with ", " amps and ", " ohms has ", " volts."),
    ("A resistor of ", " ohm carries ", " A: voltage ", " V."),
    ("Determine V: I=", " R=", " V=", "."),
    ("A heater draws ", " A at ", " ohms: ", " V."),
    ("LED circuit: ", " A * ", " ohm = ", " volts ."),
    ("What voltage for ", " A through ", " ohm? ", " V."),
    ("Resistance ", " with current ", " yields ", " V."),
    ("A lamp with ", " A and ", " ohm has ", " V across it ."),
    ("Voltage across ", " ohm at ", " A: ", " volts."),
)

PVI_TRAIN = (
    ("Voltage ", " V, current ", " A. Power: ", " W."),
    ("P = ", " * ", " = ", "."),
    ("Electrical power: V=", " I=", " P=", " W."),
    ("", " V at ", " A gives power ", " watts."),
    ("Circuit: V=", " V, I=", " A. P=", " W."),
    ("How much power from ", " V and ", " A? ", " W."),
    ("P = VI: V=", " I=", " so P=", "."),
    ("A device at ", " V drawing ", " A uses ", " W."),
    ("The power consumption is ", " V * ", " A = ", " W."),
    ("Electrical load: ", " volts, ", " amps = ", " watts."),
    ("Power dissipation: V=", " I=", " P=", " W."),
    ("If voltage is ", " V and current is ", " A, power = ", " W."),
    ("", " volts at ", " amps: power is ", "."),
    ("Power usage: ", " * ", " = ", " W."),
    ("A charger at ", " V and ", " A delivers ", " watts."),
    ("Wattage: ", " V times ", " A equals ", " W."),
    ("Electric heater: ", " V, ", " A, consuming ", " watts."),
    ("A supply at ", " V outputting ", " A provides ", " W of power."),
)

PVI_NOVEL = (
    ("Calculate power: V=", " I=", " gives P=", " W."),
    ("A ", " V source drives ", " A . Power is ", " W ."),
    ("Electrical: voltage ", " current ", " power ", "."),
    ("Circuit with ", " volts and ", " amps uses ", " watts."),
    ("A battery at ", " V powering ", " A: ", " W."),
    ("Determine: V=", " I=", " P=", "."),
    ("A motor at ", " V draws ", " A consuming ", " watts."),
    ("Power from ", " V and ", " A is ", " W ."),
    ("Appliance: ", " V * ", " A = ", " watts."),
    ("Solar panel: ", " V at ", " A produces ", " W."),
    ("Generator output: ", " volts, ", " amps, ", " watts."),
    ("A fan running at ", " V and ", " A uses ", " W ."),
)

BUOY_TRAIN = (
    ("Buoyant force: density ", " kg/m^3, displaced volume ", " m^3, g = ", " m/s^2. Buoyancy: ", " N."),
    ("Buoyant F_b = ", " * ", " * ", " = ", " N."),
    ("Buoyancy: rho=", " V=", " g=", " F=", " N."),
    ("Displaced fluid: ", " kg/m^3 displacing ", " m^3 at g=", " gives buoyant force ", " N."),
    ("Buoyant force: density ", ", displaced volume ", ", gravity ", " = ", " N."),
    ("Archimedes buoyancy: rho=", " Vol=", " g=", " F_b=", "."),
    ("F_b = rho*V*g: rho=", " V=", " g=", " F_b=", "."),
    ("An object in fluid of density ", " displaces ", " m^3 at g=", ". Buoyant force: ", " N."),
    ("The buoyancy is ", " kg/m^3 * ", " m^3 * ", " m/s^2 = ", " N."),
    ("Fluid density ", ", volume ", ", gravity ", " gives upward force ", " N."),
    ("Submerged body: rho=", " V=", " g=", " buoyancy=", "."),
    ("", " kg/m^3 * ", " m^3 * ", " m/s^2 = ", " newtons buoyancy."),
    ("Archimedes principle: density ", " * volume ", " * g=", " yields ", " N."),
    ("A float in ", " kg/m^3 fluid displacing ", " m^3 with g=", ": F=", " N."),
    ("Buoyancy calculation: ", " * ", " * ", " = ", " N."),
    ("Upthrust: fluid density ", " kg/m^3, displaced volume ", " m^3, g ", " m/s^2. Force: ", " N."),
    ("A body displacing ", " m^3 in ", " kg/m^3 fluid at g=", " feels ", " N."),
    ("What buoyant force: rho=", " V=", " g=", "? ", " N."),
)

BUOY_NOVEL = (
    ("Calculate buoyant force: rho=", " V=", " g=", " gives F=", " N."),
    ("A displaced fluid of ", " kg/m^3 displaces ", " m^3 . At g=", " the buoyant force is ", " N ."),
    ("Buoyant force from density ", " displaced volume ", " gravity ", " equals ", " N."),
    ("Archimedes buoyancy: ", " * ", " * ", " = ", " newtons."),
    ("A ship in fluid of density ", " displaces ", " m^3 at g=", ". Upthrust: ", " N."),
    ("Balloon: rho=", " V=", " g=", " lift=", " N ."),
    ("Determine buoyancy: ", " * ", " * ", " = ", "."),
    ("Cork in liquid: density ", " volume ", " gravity ", " force ", " N."),
    ("Submersible: rho=", " displaced V=", " g=", " buoyancy=", " N ."),
    ("Fluid pushes up: ", " kg/m^3 * ", " m^3 * ", " m/s^2 = ", " N."),
    ("A block in water (", " kg/m^3) displaces ", " m^3 at g=", ": F=", " N ."),
    ("Upward force on object: density ", " volume ", " g ", " gives ", " newtons."),
)

HYDRO_TRAIN = (
    ("Density ", " kg/m^3, g = ", " m/s^2, depth ", " m. Hydrostatic pressure: ", " Pa."),
    ("Hydrostatic P = ", " * ", " * ", " = ", " Pa."),
    ("Hydrostatic: rho=", " g=", " h=", " P=", " Pa."),
    ("Fluid depth pressure: ", " kg/m^3 at g=", " depth ", " m gives ", " Pa."),
    ("Pressure at depth: density ", ", gravity ", ", height ", " = ", " Pa."),
    ("Water depth pressure: rho=", " g=", " h=", " P=", "."),
    ("P = rho*g*h: rho=", " g=", " h=", " P=", "."),
    ("At ", " kg/m^3 density with g=", " m/s^2 at depth ", " m: pressure ", " Pa."),
    ("The pressure at depth is ", " * ", " * ", " = ", " Pa."),
    ("Fluid pressure: density ", " kg/m^3, g ", " m/s^2, height ", " m gives ", " Pa."),
    ("A diver at ", " kg/m^3 fluid, g=", ", depth ", " m feels ", " Pa."),
    ("", " kg/m^3, g=", " m/s^2, h=", " m -> P=", " pascals."),
    ("Pressure from fluid: ", " * ", " * ", " = ", " Pa."),
    ("Ocean pressure: density ", " gravity ", " depth ", " result ", " Pa."),
    ("Gauge pressure: rho=", " g=", " h=", " P=", " Pa."),
    ("At depth ", " m in fluid of density ", " with g=", ": pressure ", " Pa."),
    ("Hydrostatic calculation: ", " kg/m^3 * ", " m/s^2 * ", " m = ", " Pa."),
    ("What pressure at depth: rho=", " g=", " h=", "? ", " Pa."),
)

HYDRO_NOVEL = (
    ("Calculate hydrostatic pressure: rho=", " g=", " h=", " gives P=", " Pa."),
    ("At density ", " and g=", " the depth pressure at ", " m depth is ", " Pa ."),
    ("Hydrostatic: density ", " gravity ", " depth ", " pressure ", " Pa."),
    ("Fluid depth: ", " kg/m^3 gravity ", " depth ", " has pressure ", "."),
    ("A submarine at ", " kg/m^3 density, g=", " at depth ", " m: ", " Pa."),
    ("Determine: rho=", " g=", " h=", " P=", "."),
    ("Pool pressure: fluid ", " kg/m^3 gravity ", " depth ", " m gives ", " Pa ."),
    ("Tank at depth: density ", " g=", " h=", " yields ", " Pa."),
    ("Lake: rho=", " g=", " depth=", " pressure=", " Pa ."),
    ("Pressure computation: ", " * ", " * ", " = ", " pascals."),
    ("A well at depth ", " m in ", " kg/m^3 fluid (g=", "): ", " Pa ."),
    ("Fluid column: density ", " gravity ", " height ", " pressure ", " Pa."),
)

LENS_TRAIN = (
    ("Object at ", " cm, image at ", " cm. Focal length: ", " cm."),
    ("do = ", " cm, di = ", " cm. f = ", " cm."),
    ("Thin lens: do=", " di=", " f=", "."),
    ("Object distance ", " and image distance ", " give focal length ", " cm."),
    ("1/f = 1/", " + 1/", ". f = ", "."),
    ("Lens: do=", " di=", " f=", " cm."),
    ("A lens with object at ", " cm and image at ", " cm has focal length ", " cm."),
    ("Thin lens equation: do=", " di=", " yields f=", "."),
    ("Object placed at ", " cm, image forms at ", " cm. f = ", " cm."),
    ("Converging lens: do=", " di=", " f=", " cm."),
    ("Focal length from object distance ", " and image distance ", " is ", " cm."),
    ("1/f = 1/", " + 1/", " so f=", " cm."),
    ("If do=", " cm and di=", " cm then f=", "."),
    ("Lens problem: object ", " cm, image ", " cm. Focal length: ", " cm."),
    ("The focal length is computed from do=", " and di=", ": f=", " cm."),
    ("A magnifying lens: do=", " di=", " f=", " cm."),
    ("Camera lens: object at ", " cm, image at ", " cm gives f=", " cm."),
    ("Optics calculation: do=", " di=", " f=", "."),
)

LENS_NOVEL = (
    ("Calculate focal length: do=", " di=", " gives f=", " cm."),
    ("A lens forms an image at ", " cm from object at ", " cm . f = ", " cm ."),
    ("Thin lens equation: object ", " image ", " focal ", " cm."),
    ("Optics: do=", " di=", " f=", "."),
    ("Microscope lens: do=", " di=", " focal=", " cm."),
    ("Determine f: object ", " cm image ", " cm. f=", "."),
    ("A projector lens with do=", " and di=", " has f=", " cm ."),
    ("Lens formula: ", " cm and ", " cm give f=", " cm."),
    ("Telescope optics: do=", " di=", " f=", " cm ."),
    ("From do=", " cm and di=", " cm compute f=", "."),
    ("Spectacles: object ", " image ", " focal length ", " cm ."),
    ("Find f from object distance ", " and image distance ", ": ", " cm."),
)

MALUS_TRAIN = (
    ("Initial intensity ", ", angle ", " degrees. Transmitted: ", "."),
    ("I = ", " * cos^2(", " deg) = ", "."),
    ("Malus law: I0=", " theta=", " I=", "."),
    ("Polarizer: intensity ", " at ", " degrees gives ", "."),
    ("Light at ", " through polarizer at ", " deg: ", "."),
    ("I0=", " angle=", " I=", "."),
    ("Malus law: I = I0*cos^2(theta). I0=", " theta=", " I=", "."),
    ("A polarizer transmits from ", " at angle ", " deg: ", "."),
    ("Transmitted intensity: I0=", " angle=", " result=", "."),
    ("Polarization: starting at ", " with ", " deg polarizer gives ", "."),
    ("After the polarizer: initial ", ", angle ", " degrees, final ", "."),
    ("Light intensity ", " through ", " degree filter: ", "."),
    ("The transmitted light from ", " at angle ", " is ", "."),
    ("Cos-squared law: ", " * cos^2(", ") = ", "."),
    ("Polarized beam: I0=", " at ", " deg -> I=", "."),
    ("Optical filter: intensity ", " angle ", " output ", "."),
    ("", " intensity through ", " deg polarizer = ", "."),
    ("Malus: ", " at ", " degrees yields ", "."),
)

MALUS_NOVEL = (
    ("Calculate: I0=", " theta=", " deg gives I=", "."),
    ("Intensity ", " passes through polarizer at ", " degrees . Result: ", " ."),
    ("Malus: initial ", " angle ", " transmitted ", "."),
    ("Polarized light: ", " at ", " deg -> ", "."),
    ("A beam of ", " through a ", " degree analyzer: ", "."),
    ("Determine intensity: I0=", " theta=", " I=", "."),
    ("Sunglasses: initial ", " at ", " degrees transmits ", " ."),
    ("I0*cos^2(theta): ", " * cos^2(", ") = ", "."),
    ("Light from ", " at ", " deg after polarizer: ", "."),
    ("Compute: intensity ", " angle ", " result ", "."),
    ("Polaroid filter: ", " at ", " degrees gives ", " ."),
    ("After polarization: ", " initial, ", " degrees, ", " final."),
)

SLIT_TRAIN = (
    ("Slit spacing ", " mm, order ", ", wavelength ", " nm, screen ", " m. y = ", " mm."),
    ("y = ", " * ", " * ", " / ", " = ", "."),
    ("Double slit: d=", " m=", " lam=", " L=", " y=", "."),
    ("Diffraction: d=", " order=", " lambda=", " L=", " position=", "."),
    ("Slit d=", " for order ", " at lambda=", " screen=", " gives y=", "."),
    ("", " slit, m=", " lam=", " L=", " -> y=", "."),
    ("y = m*lambda*L/d: d=", " m=", " lam=", " L=", " y=", "."),
    ("Double slit experiment: spacing ", " order ", " wavelength ", " distance ", " fringe at ", "."),
    ("Fringe location: d=", " m=", " lambda=", " L=", " y=", "."),
    ("Interference pattern: slit ", " order ", " wavelength ", " screen ", " bright fringe ", "."),
    ("The fringe position for d=", " m=", " lam=", " L=", " is y=", "."),
    ("Young's experiment: d=", " m=", " lam=", " L=", " y=", "."),
    ("Bright fringe: spacing ", " order ", " lambda ", " screen ", " at y=", "."),
    ("Slit separation ", " with order ", " wavelength ", " screen ", " m: y = ", "."),
    ("Light through slits d=", " order ", " wavelength ", " to screen ", " gives ", "."),
    ("Wave optics: d=", " m=", " lam=", " L=", " position ", "."),
    ("Double slit formula: ", " slit, order ", " lambda ", " L=", " y=", "."),
    ("Interference fringe: d=", " m=", " lambda=", " screen=", " result=", "."),
)

SLIT_NOVEL = (
    ("Calculate: d=", " m=", " lam=", " L=", " gives y=", "."),
    ("A double slit with d=", " shows order ", " at lambda=", " on screen ", " m away at y=", " ."),
    ("Fringe position: d=", " order=", " wavelength=", " distance=", " y=", "."),
    ("Interference: slit=", " order=", " lambda=", " screen=", " y=", "."),
    ("Experiment: slit d=", " order ", " wavelength ", " screen ", " bright spot at ", "."),
    ("Determine fringe: d=", " m=", " lam=", " L=", " y=", "."),
    ("A laser through slits d=", " order ", " lambda ", " screen ", ": fringe at ", " ."),
    ("Wave interference: ", " slit ", " order ", " lambda ", " screen gives ", "."),
    ("Compute: d=", " m=", " lambda=", " L=", " y=", "."),
    ("Young's double slit: d=", " m=", " lam=", " L=", " answer=", "."),
    ("Laser lab: d=", " m=", " wavelength ", " screen ", " m -> y=", " ."),
    ("Optics problem: slit=", " order=", " lambda=", " distance=", " fringe=", "."),
)

TRAIN_TEMPLATES = {
    EQ_V_UAT: V_UAT_TRAIN,
    EQ_S_UAT: S_UAT_TRAIN,
    EQ_FMA: FMA_TRAIN,
    EQ_PMV: PMV_TRAIN,
    EQ_WFD: WFD_TRAIN,
    EQ_PWT: PWT_TRAIN,
    EQ_QMCDT: QMCDT_TRAIN,
    EQ_QML: QML_TRAIN,
    EQ_VIR: VIR_TRAIN,
    EQ_PVI: PVI_TRAIN,
    EQ_BUOYANCY: BUOY_TRAIN,
    EQ_HYDROSTATIC: HYDRO_TRAIN,
    EQ_THIN_LENS: LENS_TRAIN,
    EQ_MALUS: MALUS_TRAIN,
    EQ_DOUBLE_SLIT: SLIT_TRAIN,
}

NOVEL_TEMPLATES = {
    EQ_V_UAT: V_UAT_NOVEL,
    EQ_S_UAT: S_UAT_NOVEL,
    EQ_FMA: FMA_NOVEL,
    EQ_PMV: PMV_NOVEL,
    EQ_WFD: WFD_NOVEL,
    EQ_PWT: PWT_NOVEL,
    EQ_QMCDT: QMCDT_NOVEL,
    EQ_QML: QML_NOVEL,
    EQ_VIR: VIR_NOVEL,
    EQ_PVI: PVI_NOVEL,
    EQ_BUOYANCY: BUOY_NOVEL,
    EQ_HYDROSTATIC: HYDRO_NOVEL,
    EQ_THIN_LENS: LENS_NOVEL,
    EQ_MALUS: MALUS_NOVEL,
    EQ_DOUBLE_SLIT: SLIT_NOVEL,
}


# ---------------------------------------------------------------------------
# Word problem templates with distractor information
# These contain irrelevant numbers and context in the fixed text portions.
# The model must learn to extract only the relevant variables.
# ---------------------------------------------------------------------------

SYNTH_V_UAT_TRAIN = (
    ("On a 200 m track, a sprinter starts at ", " m/s and accelerates at ", " m/s^2 for ", " s. Final velocity: ", " m/s."),
    ("At 3 PM on a 25 degree day, a car going ", " m/s gains ", " m/s^2 for ", " s reaching ", " m/s."),
    ("A 75 kg cyclist on a 10 km course starts at ", " m/s with acceleration ", " m/s^2 for ", " s. Speed: ", " m/s."),
    ("In a 400 m race, lane 3, initial speed ", " m/s and acceleration ", " m/s^2 over ", " s gives ", " m/s."),
    ("The 2nd of 5 cars starts at ", " m/s, accelerates at ", " for ", " s. Its speed is now ", " m/s."),
    ("After 3 pit stops on a 50 lap race, the car at ", " m/s gains ", " m/s^2 for ", " s: ", " m/s."),
)

SYNTH_V_UAT_NOVEL = (
    ("A 1200 kg truck on highway 95 going ", " m/s accelerates at ", " m/s^2 for ", " s to reach ", " m/s."),
    ("In the 100 m dash at the 2024 Olympics, starting at ", " m/s with ", " m/s^2 for ", " s gives ", " m/s."),
    ("During a 45 minute test drive on a 5 km track, speed ", " m/s plus ", " m/s^2 times ", " s = ", " m/s."),
    ("A 500 g ball on a 30 degree ramp starts at ", " m/s, acceleration ", " for ", " s: final speed ", " m/s."),
)

SYNTH_S_UAT_TRAIN = (
    ("A 50 kg skateboarder on a 150 m hill at ", " m/s with ", " m/s^2 for ", " s covers ", " m."),
    ("On a 3 lane highway, the middle car at ", " m/s accelerates at ", " m/s^2 for ", " s traveling ", " m."),
    ("In the 4th quarter with 20 seconds left, the ball at ", " m/s gains ", " m/s^2 for ", " s over ", " m."),
    ("A 2000 kg boat on a 5 km lake at ", " m/s with ", " m/s^2 for ", " s moves ", " m."),
    ("During lap 7 of 12, velocity ", " m/s and acceleration ", " m/s^2 for ", " s yields distance ", " m."),
    ("At elevation 500 m on a 15 degree slope, speed ", " and accel ", " for ", " seconds: displacement ", " m."),
)

SYNTH_S_UAT_NOVEL = (
    ("A 90 kg runner in lane 4 of an 8 lane track at ", " m/s with ", " m/s^2 for ", " s goes ", " m."),
    ("On the 3rd floor of a 10 story parking garage, a car at ", " m/s accelerates ", " m/s^2 for ", " s: ", " m."),
    ("In a 50 meter pool, a swimmer at ", " m/s gains ", " m/s^2 for ", " s and covers ", " m."),
    ("A 35 kg child on a 2 m sled starting at ", " m/s with ", " m/s^2 for ", " s slides ", " m."),
)

SYNTH_FMA_TRAIN = (
    ("A 3 m tall box on floor 2 of a warehouse. Mass ", " kg, acceleration ", " m/s^2. Force: ", " N."),
    ("In a lab with 12 stations, experiment 4 uses mass ", " kg at ", " m/s^2. Force = ", " N."),
    ("On a 20 degree incline at 500 m elevation, a ", " kg crate at ", " m/s^2 needs ", " N."),
    ("The 3rd car in a 5 car train weighs ", " kg and accelerates at ", " m/s^2. Force: ", " N."),
    ("At station 7 on line B, a ", " kg cart pushed at ", " m/s^2 requires ", " N."),
    ("After 10 minutes of warm-up in a 25 C room, mass ", " and acceleration ", " gives force ", "."),
)

SYNTH_FMA_NOVEL = (
    ("A 150 cm long shelf holds a ", " kg box that accelerates at ", " m/s^2 . Force: ", " N ."),
    ("In round 3 of 5, a ", " kg robot at ", " m/s^2 pushes with ", " N."),
    ("On planet X with 2 moons, a ", " kg probe at ", " m/s^2 needs force ", " N."),
    ("Team 4 of 8 tests a ", " kg payload at ", " m/s^2 requiring ", " newtons."),
)

SYNTH_PMV_TRAIN = (
    ("In a 50 m long bowling alley, a ", " kg ball at ", " m/s has momentum ", " kg*m/s."),
    ("The 2nd of 3 billiard balls, mass ", " kg at speed ", " m/s: p = ", " kg*m/s."),
    ("On a 100 m track at 20 C, an object of ", " kg moving at ", " m/s has momentum ", " kg*m/s."),
    ("After 5 bounces on a 3 m table, mass ", " kg at ", " m/s carries ", " kg*m/s."),
    ("In experiment 12 at lab bench 4, a ", " kg sample at ", " m/s: momentum = ", " kg*m/s."),
    ("A 2 m diameter wheel with mass ", " kg rolling at ", " m/s has momentum ", " kg*m/s."),
)

SYNTH_PMV_NOVEL = (
    ("In a 30 m hallway on the 5th floor, a ", " kg cart at ", " m/s has ", " kg*m/s momentum."),
    ("Player 7 kicks a ", " kg ball at ", " m/s . Momentum is ", " kg*m/s ."),
    ("At mile 13 of a 26 mile race, a ", " kg runner at ", " m/s carries ", " kg*m/s."),
    ("The 4th of 10 test subjects, ", " kg moving at ", " m/s: p=", " kg*m/s."),
)

SYNTH_WFD_TRAIN = (
    ("A 80 kg worker on a 10 m scaffold applies ", " N over ", " m. Work: ", " J."),
    ("In section 3 of a 5 part assembly, force ", " N moves part ", " m. W = ", " J."),
    ("On a 30 degree ramp that is 15 m long, a ", " N push over ", " m does ", " J."),
    ("The 2nd of 4 pistons exerts ", " N over ", " m stroke. Work done: ", " J."),
    ("At altitude 2000 m in a 25 C environment, ", " N applied over ", " m = ", " J."),
    ("During hour 3 of an 8 hour shift, a crane applies ", " N across ", " m: ", " joules."),
)

SYNTH_WFD_NOVEL = (
    ("A 200 kg crate on floor 5 needs ", " N over ", " m of pushing. Work: ", " J ."),
    ("In test 8 of 20, force ", " N times distance ", " m gives ", " joules."),
    ("On a 45 degree slope, 3 km from base camp, ", " N over ", " m: W=", " J."),
    ("The 6th motor of 12 applies ", " N across ", " m producing ", " J ."),
)

SYNTH_PWT_TRAIN = (
    ("A 500 W rated motor. Work of ", " J in ", " s gives actual power ", " W."),
    ("In the 3rd cycle of 10, energy of ", " J is delivered in ", " s. P = ", " W."),
    ("On a 220 V circuit with 3 outlets, work ", " J in ", " s means ", " watts."),
    ("After 5 hours of operation at 40 C, the device does ", " J in ", " s: ", " W."),
    ("The 7th of 15 pumps delivers ", " J over ", " s producing ", " watts."),
    ("At station 2, rated for 10000 W max, output is ", " J / ", " s = ", " W."),
)

SYNTH_PWT_NOVEL = (
    ("A 100 m deep well with 3 pumps. One does ", " J in ", " s. Power: ", " W ."),
    ("On a 12 V system with 50 Ah battery, work ", " J in ", " s = ", " watts."),
    ("Team 5 of 8 measures ", " J over ", " s yielding ", " W."),
    ("At 3000 RPM with 4 cylinders, energy ", " J in ", " s: power ", " W ."),
)

SYNTH_QMCDT_TRAIN = (
    ("In a 500 mL beaker at room temp 22 C, mass ", " kg (c=", " J/kgK) heated ", " K: Q = ", " J."),
    ("Lab experiment 3 of 8: sample of ", " kg, specific heat ", " J/kgK, heated by ", " K needs ", " J."),
    ("A 2 cm thick 10 cm wide plate of ", " kg with c=", " warmed ", " K costs ", " J."),
    ("On burner 2 of a 4 burner stove, ", " kg at c=", " gains ", " K absorbing ", " J."),
    ("After 5 minutes in a 200 W oven, a ", " kg piece (c=", ") rises ", " K: Q=", " J."),
    ("In a 1 L calorimeter at 15 C, mass ", " with specific heat ", " over ", " K: energy ", " J."),
)

SYNTH_QMCDT_NOVEL = (
    ("A 50 cm diameter pot on a 1500 W burner holds ", " kg (c=", ") heated ", " K: ", " J ."),
    ("In a 3 story building at 20 C, heating ", " kg (c=", " J/kgK) by ", " K requires ", " J."),
    ("Trial 9 of 12: material of ", " kg, c=", ", warmed ", " K gives Q=", " J."),
    ("A 10 cm sample 5 mm thick, mass ", " with c=", " heated ", " K: ", " joules ."),
)

SYNTH_QML_TRAIN = (
    ("In a 500 mL crucible at 1000 C, a ", " kg sample with L=", " J/kg needs ", " J to melt."),
    ("Phase change experiment 2 of 6: mass ", " at latent heat ", " gives Q=", " J."),
    ("A 10 cm cube at its 660 C melting point. Mass ", " kg, L=", " J/kg. Energy: ", " J."),
    ("Using furnace 3 of 5, rated at 2000 W, melting ", " kg at L=", " requires ", " J."),
    ("After 30 minutes at 100 C in a 2 L vessel, ", " kg with L=", " needs ", " J."),
    ("At 1 atm pressure in a 20 cm diameter vessel, ", " kg at L=", " requires ", " J."),
)

SYNTH_QML_NOVEL = (
    ("A 3 kg mold in a 1200 C kiln. Sample of ", " kg at L=", " J/kg: Q=", " J ."),
    ("In trial 7, a 5 cm pellet of ", " kg with L=", " absorbs ", " joules."),
    ("At altitude 3000 m where boiling is at 90 C, ", " kg with L=", " needs ", " J ."),
    ("Foundry oven 4 of 8 processes ", " kg at L=", " J/kg costing ", " J."),
)

SYNTH_VIR_TRAIN = (
    ("On a 24 V circuit with 3 resistors in series, one carries ", " A at ", " ohm: V = ", " V."),
    ("Board revision 5, component R7: current ", " A, resistance ", " ohm gives ", " volts."),
    ("In a 100 W circuit at 50 Hz, with I=", " A and R=", " ohm the voltage is ", " V."),
    ("A 10 cm long 2 mm diameter wire. Current ", " A, resistance ", " ohm: voltage ", " V."),
    ("At junction 3 in a 5 node network, ", " A through ", " ohm drops ", " V."),
    ("PCB layer 2 of 4, trace 12: carrying ", " A across ", " ohm = ", " V."),
)

SYNTH_VIR_NOVEL = (
    ("A 12 V battery with 6 branches. One branch: I=", " R=", " V=", " V ."),
    ("In a 3 phase 480 V system, one leg carries ", " A at ", " ohm: ", " volts."),
    ("Room 204, rack 3, server 7: current ", " A, resistance ", " ohm gives ", " V ."),
    ("On a 50 meter cable run at 20 AWG, ", " A through ", " ohm drops ", " V."),
)

SYNTH_PVI_TRAIN = (
    ("On a 120 V 15 A branch circuit, the load at ", " V drawing ", " A uses ", " W."),
    ("Appliance #3 in a 5 device setup: voltage ", " V at ", " A consumes ", " watts."),
    ("A 2 m tall 50 kg cabinet rated for 240 V. Operating at ", " V and ", " A: power ", " W."),
    ("At outlet 4 of 8 on a 20 A circuit, the device at ", " V draws ", " A for ", " W."),
    ("After 2 hours of run time at 60 Hz, voltage ", " and current ", " gives power ", " W."),
    ("Panel B, breaker 7 of 20: load at ", " V drawing ", " A = ", " watts."),
)

SYNTH_PVI_NOVEL = (
    ("In a 3 bedroom house with 15 circuits, one at ", " V drawing ", " A uses ", " W ."),
    ("Factory floor 2, machine 9: voltage ", " V at ", " A yields ", " watts."),
    ("A 50 Hz 230 V system. The device at ", " V and ", " A consumes ", " W ."),
    ("Solar array panel 12 of 36 outputs ", " V at ", " A: power ", " W."),
)

SYNTH_BUOY_TRAIN = (
    ("In a 10 m deep 100 m^3 pool, fluid density ", " kg/m^3 displaces ", " m^3 at g=", " m/s^2: F=", " N."),
    ("At 4 C in a 500 L tank, density ", " displacing volume ", " with g=", " gives buoyancy ", " N."),
    ("A 5 m long 2 m wide boat. Fluid rho=", " V=", " g=", " buoyant force=", " N."),
    ("3 objects in a 20 L beaker. Object 2: rho=", " V=", " g=", " F_b=", " N."),
    ("At depth 8 m in a 50 m^2 lake, density ", " displacing ", " m^3 at g=", ": ", " N."),
    ("Lab beaker 4 of 6, fluid rho=", " displaced volume ", " gravity ", ". Force: ", " N."),
)

SYNTH_BUOY_NOVEL = (
    ("A 30 m long ship in 15 C water. Density ", " volume ", " g=", " buoyancy ", " N ."),
    ("In 1 atm pressure at a 200 m deep trench, rho=", " V=", " g=", " F=", " N."),
    ("Float test 5 of 10: fluid density ", " displaced volume ", " g=", " gives ", " N ."),
    ("A 2 kg 10 cm diameter ball in fluid of rho=", " displacing ", " m^3 at g=", ": ", " N."),
)

SYNTH_HYDRO_TRAIN = (
    ("In a 200 L tank at 25 C with 3 sensors, fluid density ", " g=", " depth ", " m: P=", " Pa."),
    ("At the 5th floor of a 10 story building, rho=", " g=", " h=", " pressure=", " Pa."),
    ("A 50 cm diameter pipe rated for 10 MPa. Fluid rho=", " g=", " depth ", " m: ", " Pa."),
    ("Ocean station 4, sensor 7 of 12. Density ", " gravity ", " depth ", " pressure: ", " Pa."),
    ("In a 2 km deep reservoir behind a 100 m dam, rho=", " g=", " h=", " P=", " Pa."),
    ("A 1 m^2 cross section column of fluid. Rho=", " g=", " h=", " gives P=", " Pa."),
)

SYNTH_HYDRO_NOVEL = (
    ("A 500 m deep mine shaft in 15 C rock. Fluid rho=", " g=", " depth ", ": P=", " Pa ."),
    ("In a 20 L pressure vessel rated at 50 bar, rho=", " g=", " h=", " pressure=", " Pa."),
    ("Core sample 3 of 8 at 100 m elevation. Density ", " gravity ", " depth ", " yields ", " Pa ."),
    ("Dive site 2, at a 1 km deep canyon: rho=", " g=", " h=", " P=", " Pa."),
)

SYNTH_LENS_TRAIN = (
    ("A 5 cm diameter lens in a 30 cm tube. Object at ", " cm, image at ", " cm. f=", " cm."),
    ("Experiment 3 of 7 on a 2 m optical bench. do=", " di=", " f=", " cm."),
    ("A 10x magnification system. Object distance ", " and image distance ", " give f=", " cm."),
    ("In a 50 cm long camera body. Object at ", " cm, image at ", " cm: focal length ", " cm."),
    ("Lens 2 of 4 in a compound system, 3 cm thick. do=", " di=", " f=", "."),
    ("At wavelength 550 nm in a 20 cm aperture, object ", " image ", " gives f=", " cm."),
)

SYNTH_LENS_NOVEL = (
    ("A 2 inch telescope with 4 lenses. Lens 1: do=", " di=", " f=", " cm ."),
    ("In a 100 mm focal length 35 mm camera, do=", " di=", " f=", " cm."),
    ("Lab station 6 of 12 with a 1 m rail: object ", " image ", " focal ", " cm ."),
    ("A 75 mm aperture f/2.8 system. Object at ", " image at ", " gives f=", "."),
)

SYNTH_MALUS_TRAIN = (
    ("In a 2 m optical path with 3 filters, initial intensity ", " through a ", " degree polarizer: ", "."),
    ("Experiment 4 at 550 nm wavelength. I0=", " angle=", " degrees. I=", "."),
    ("A 5 mW laser through a 10 cm filter. Starting at ", " through ", " deg: ", "."),
    ("On a 1 m bench with 2 polarizers, the first reduces ", " at ", " degrees to ", "."),
    ("Lab 301 at 22 C. Beam intensity ", " through polarizer at ", " deg gives ", "."),
    ("The 3rd filter of 5 in a 50 cm tube. Input ", " angle ", " output ", "."),
)

SYNTH_MALUS_NOVEL = (
    ("A 100 mW source through 2 filters on a 3 m rail. Intensity ", " at ", " degrees: ", " ."),
    ("Polarimetry run 7 at 632 nm. I0=", " theta=", " result=", " ."),
    ("In a 20 cm diameter setup with 4 mounts, intensity ", " at ", " deg: ", "."),
    ("Day 2 of a 5 day experiment. Starting intensity ", " through ", " degrees gives ", "."),
)

SYNTH_SLIT_TRAIN = (
    ("In a 3 m long darkroom at 550 nm, slits d=", " order=", " lambda=", " screen=", " y=", " mm."),
    ("Experiment 5 of 10 on table 3. Slit spacing ", " order ", " wavelength ", " distance ", " fringe: ", "."),
    ("A 100 mW laser through 50 um wide slits. d=", " m=", " lam=", " L=", " y=", "."),
    ("Using detector 2 of 8 on a 1 m screen. d=", " order ", " lambda ", " L=", " gives y=", "."),
    ("At room temp 20 C with 60% humidity. Slit d=", " m=", " lam=", " screen=", " position=", "."),
    ("PhD thesis figure 12. d=", " m=", " lambda=", " L=", " y=", "."),
)

SYNTH_SLIT_NOVEL = (
    ("In lab 204 with 3 optical tables, setup 2. d=", " m=", " lam=", " L=", " y=", " ."),
    ("A 5 mW HeNe laser at 632 nm. Slit ", " order ", " wavelength ", " screen ", " fringe at ", "."),
    ("Undergraduate lab 7, session 3 of 4. d=", " m=", " lambda=", " L=", " result=", " ."),
    ("At 1 atm and 25 C on a vibration-isolated table: d=", " m=", " lam=", " L=", " y=", "."),
)

SYNTH_TRAIN_TEMPLATES = {
    EQ_V_UAT: SYNTH_V_UAT_TRAIN,
    EQ_S_UAT: SYNTH_S_UAT_TRAIN,
    EQ_FMA: SYNTH_FMA_TRAIN,
    EQ_PMV: SYNTH_PMV_TRAIN,
    EQ_WFD: SYNTH_WFD_TRAIN,
    EQ_PWT: SYNTH_PWT_TRAIN,
    EQ_QMCDT: SYNTH_QMCDT_TRAIN,
    EQ_QML: SYNTH_QML_TRAIN,
    EQ_VIR: SYNTH_VIR_TRAIN,
    EQ_PVI: SYNTH_PVI_TRAIN,
    EQ_BUOYANCY: SYNTH_BUOY_TRAIN,
    EQ_HYDROSTATIC: SYNTH_HYDRO_TRAIN,
    EQ_THIN_LENS: SYNTH_LENS_TRAIN,
    EQ_MALUS: SYNTH_MALUS_TRAIN,
    EQ_DOUBLE_SLIT: SYNTH_SLIT_TRAIN,
}

SYNTH_NOVEL_TEMPLATES = {
    EQ_V_UAT: SYNTH_V_UAT_NOVEL,
    EQ_S_UAT: SYNTH_S_UAT_NOVEL,
    EQ_FMA: SYNTH_FMA_NOVEL,
    EQ_PMV: SYNTH_PMV_NOVEL,
    EQ_WFD: SYNTH_WFD_NOVEL,
    EQ_PWT: SYNTH_PWT_NOVEL,
    EQ_QMCDT: SYNTH_QMCDT_NOVEL,
    EQ_QML: SYNTH_QML_NOVEL,
    EQ_VIR: SYNTH_VIR_NOVEL,
    EQ_PVI: SYNTH_PVI_NOVEL,
    EQ_BUOYANCY: SYNTH_BUOY_NOVEL,
    EQ_HYDROSTATIC: SYNTH_HYDRO_NOVEL,
    EQ_THIN_LENS: SYNTH_LENS_NOVEL,
    EQ_MALUS: SYNTH_MALUS_NOVEL,
    EQ_DOUBLE_SLIT: SYNTH_SLIT_NOVEL,
}


def generate_params(rng: random.Random, eq_type: int) -> dict:
    if eq_type == EQ_V_UAT:
        u = rng.randint(0, 99)
        a = rng.randint(0, 99)
        t = rng.randint(1, 9)
        output = u + a * t
        return {"input_vals": [u, a, t], "input_widths": [2, 2, 1], "output": output}

    elif eq_type == EQ_S_UAT:
        u = rng.randint(0, 99)
        t = rng.randint(1, 9)
        a = rng.randint(0, 49) * 2 if t % 2 == 1 else rng.randint(0, 99)
        output = u * t + (a * t * t) // 2
        return {"input_vals": [u, a, t], "input_widths": [2, 2, 1], "output": output}

    elif eq_type == EQ_FMA:
        m = rng.randint(1, 99)
        a = rng.randint(1, 99)
        output = m * a
        return {"input_vals": [m, a], "input_widths": [2, 2], "output": output}

    elif eq_type == EQ_PMV:
        m = rng.randint(1, 99)
        v = rng.randint(1, 99)
        output = m * v
        return {"input_vals": [m, v], "input_widths": [2, 2], "output": output}

    elif eq_type == EQ_WFD:
        F = rng.randint(1, 99)
        d = rng.randint(1, 99)
        output = F * d
        return {"input_vals": [F, d], "input_widths": [2, 2], "output": output}

    elif eq_type == EQ_PWT:
        t = rng.randint(1, 9)
        quotient = rng.randint(1, 99)
        W = quotient * t
        return {"input_vals": [W, t], "input_widths": [3, 1], "output": quotient}

    elif eq_type == EQ_QMCDT:
        m = rng.randint(1, 30)
        c = rng.randint(1, 30)
        DT = rng.randint(1, 30)
        output = m * c * DT
        return {"input_vals": [m, c, DT], "input_widths": [2, 2, 2], "output": output}

    elif eq_type == EQ_QML:
        m = rng.randint(1, 99)
        L = rng.randint(1, 999)
        output = m * L
        return {"input_vals": [m, L], "input_widths": [2, 3], "output": output}

    elif eq_type == EQ_VIR:
        I = rng.randint(1, 99)
        R = rng.randint(1, 99)
        output = I * R
        return {"input_vals": [I, R], "input_widths": [2, 2], "output": output}

    elif eq_type == EQ_PVI:
        V = rng.randint(1, 99)
        I = rng.randint(1, 99)
        output = V * I
        return {"input_vals": [V, I], "input_widths": [2, 2], "output": output}

    elif eq_type == EQ_BUOYANCY:
        rho = rng.randint(1, 30)
        Vol = rng.randint(1, 30)
        g = 10
        output = rho * Vol * g
        return {"input_vals": [rho, Vol, g], "input_widths": [2, 2, 2], "output": output}

    elif eq_type == EQ_HYDROSTATIC:
        rho = rng.randint(1, 30)
        g = 10
        h = rng.randint(1, 30)
        output = rho * g * h
        return {"input_vals": [rho, g, h], "input_widths": [2, 2, 2], "output": output}

    elif eq_type == EQ_THIN_LENS:
        while True:
            f = rng.randint(2, 50)
            do = rng.randint(f + 1, 200)
            di_exact = do * f / (do - f)
            di = round(di_exact)
            if 1 <= di <= 999 and abs(di - di_exact) < 0.01:
                f_check = round(1.0 / (1.0 / do + 1.0 / di))
                if 1 <= f_check <= 999999:
                    return {"input_vals": [do, di], "input_widths": [3, 3], "output": f_check}

    elif eq_type == EQ_MALUS:
        angles_deg = [0, 30, 45, 60, 90]
        theta_deg = rng.choice(angles_deg)
        theta_rad_100 = round(math.radians(theta_deg) * 100)
        cos2_map = {0: 1.0, 30: 0.75, 45: 0.5, 60: 0.25, 90: 0.0}
        cos2 = cos2_map[theta_deg]
        if theta_deg == 30:
            I0 = rng.randint(1, 249) * 4
        elif theta_deg == 60:
            I0 = rng.randint(1, 249) * 4
        elif theta_deg == 45:
            I0 = rng.randint(1, 499) * 2
        else:
            I0 = rng.randint(1, 999)
        output = round(I0 * cos2)
        return {"input_vals": [I0, theta_rad_100], "input_widths": [3, 3], "output": output, "theta_is_rad100": True}

    elif eq_type == EQ_DOUBLE_SLIT:
        while True:
            d = rng.randint(1, 99)
            m_ord = rng.randint(1, 9)
            lam = rng.randint(1, 99)
            L = rng.randint(1, 99)
            numer = m_ord * lam * L
            if numer % d == 0:
                output = numer // d
                if 0 < output <= 999999:
                    return {"input_vals": [d, m_ord, lam, L], "input_widths": [2, 1, 2, 2], "output": output}

    raise ValueError(f"Unknown eq_type: {eq_type}")


def generate_params_sci(rng: random.Random, eq_type: int) -> dict:
    """Generate parameters in mantissa+exponent (scientific notation) format.

    Returns dict with mantissas, exponents, output_mantissa, output_exponent.
    Mantissa values have no leading zeros (variable width).
    """
    if eq_type == EQ_V_UAT:
        # Additive: same exponent constraint
        common_e = rng.randint(-2, 2)
        u_m = rng.randint(0, 99)
        a_m = rng.randint(0, 99)
        t_m = rng.randint(1, 9)
        out_m = u_m + a_m * t_m
        return {
            "mantissas": [u_m, a_m, t_m],
            "exponents": [common_e, common_e, common_e],
            "output_mantissa": out_m,
            "output_exponent": common_e,
        }

    elif eq_type == EQ_FMA:
        m_m = rng.randint(1, 99)
        m_e = rng.randint(-3, 3)
        a_m = rng.randint(1, 99)
        a_e = rng.randint(-3, 3)
        return {
            "mantissas": [m_m, a_m],
            "exponents": [m_e, a_e],
            "output_mantissa": m_m * a_m,
            "output_exponent": m_e + a_e,
        }

    elif eq_type == EQ_PMV:
        m_m = rng.randint(1, 99)
        m_e = rng.randint(-3, 3)
        v_m = rng.randint(1, 99)
        v_e = rng.randint(-3, 3)
        return {
            "mantissas": [m_m, v_m],
            "exponents": [m_e, v_e],
            "output_mantissa": m_m * v_m,
            "output_exponent": m_e + v_e,
        }

    elif eq_type == EQ_WFD:
        F_m = rng.randint(1, 99)
        F_e = rng.randint(-3, 3)
        d_m = rng.randint(1, 99)
        d_e = rng.randint(-3, 3)
        return {
            "mantissas": [F_m, d_m],
            "exponents": [F_e, d_e],
            "output_mantissa": F_m * d_m,
            "output_exponent": F_e + d_e,
        }

    elif eq_type == EQ_PWT:
        # Division: generate exact quotient
        t_m = rng.randint(1, 9)
        t_e = rng.randint(-2, 2)
        quotient_m = rng.randint(1, 99)
        W_m = quotient_m * t_m
        W_e = rng.randint(-2, 2)
        return {
            "mantissas": [W_m, t_m],
            "exponents": [W_e, t_e],
            "output_mantissa": quotient_m,
            "output_exponent": W_e - t_e,
        }

    elif eq_type == EQ_QMCDT:
        m_m = rng.randint(1, 30)
        m_e = rng.randint(-2, 2)
        c_m = rng.randint(1, 30)
        c_e = rng.randint(-2, 2)
        DT_m = rng.randint(1, 30)
        DT_e = rng.randint(-2, 2)
        return {
            "mantissas": [m_m, c_m, DT_m],
            "exponents": [m_e, c_e, DT_e],
            "output_mantissa": m_m * c_m * DT_m,
            "output_exponent": m_e + c_e + DT_e,
        }

    elif eq_type == EQ_QML:
        m_m = rng.randint(1, 99)
        m_e = rng.randint(-3, 3)
        L_m = rng.randint(1, 999)
        L_e = rng.randint(-3, 3)
        return {
            "mantissas": [m_m, L_m],
            "exponents": [m_e, L_e],
            "output_mantissa": m_m * L_m,
            "output_exponent": m_e + L_e,
        }

    elif eq_type == EQ_VIR:
        I_m = rng.randint(1, 99)
        I_e = rng.randint(-3, 3)
        R_m = rng.randint(1, 99)
        R_e = rng.randint(-3, 3)
        return {
            "mantissas": [I_m, R_m],
            "exponents": [I_e, R_e],
            "output_mantissa": I_m * R_m,
            "output_exponent": I_e + R_e,
        }

    elif eq_type == EQ_PVI:
        V_m = rng.randint(1, 99)
        V_e = rng.randint(-3, 3)
        I_m = rng.randint(1, 99)
        I_e = rng.randint(-3, 3)
        return {
            "mantissas": [V_m, I_m],
            "exponents": [V_e, I_e],
            "output_mantissa": V_m * I_m,
            "output_exponent": V_e + I_e,
        }

    elif eq_type == EQ_BUOYANCY:
        rho_m = rng.randint(1, 30)
        rho_e = rng.randint(-2, 2)
        Vol_m = rng.randint(1, 30)
        Vol_e = rng.randint(-2, 2)
        g_m = 10
        g_e = 0
        return {
            "mantissas": [rho_m, Vol_m, g_m],
            "exponents": [rho_e, Vol_e, g_e],
            "output_mantissa": rho_m * Vol_m * g_m,
            "output_exponent": rho_e + Vol_e + g_e,
        }

    elif eq_type == EQ_HYDROSTATIC:
        rho_m = rng.randint(1, 30)
        rho_e = rng.randint(-2, 2)
        g_m = 10
        g_e = 0
        h_m = rng.randint(1, 30)
        h_e = rng.randint(-2, 2)
        return {
            "mantissas": [rho_m, g_m, h_m],
            "exponents": [rho_e, g_e, h_e],
            "output_mantissa": rho_m * g_m * h_m,
            "output_exponent": rho_e + g_e + h_e,
        }

    raise ValueError(f"Equation type {eq_type} not supported in sci format")


INPUT_POS_SIZE = MAX_INPUT_GROUPS * MAX_DIGITS_PER_GROUP


class PhysicsDataEncoder:
    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        self.tokenizer = tokenizer

    def build_sample(
        self,
        rng: random.Random,
        eq_type: int | None = None,
        templates: dict | None = None,
        training: bool = True,
    ) -> dict[str, Any]:
        if eq_type is None:
            eq_type = rng.choice(ALL_EQ_TYPES)

        params = generate_params(rng, eq_type)
        input_vals = params["input_vals"]
        input_widths = params["input_widths"]
        output_val = params["output"]

        if templates is None:
            tpl_list = TRAIN_TEMPLATES[eq_type]
        else:
            tpl_list = templates[eq_type]
        segments = rng.choice(tpl_list)

        n_inputs = len(input_vals)
        assert len(segments) == n_inputs + 2

        input_strs = [
            f"{val:0{width}d}" for val, width in zip(input_vals, input_widths)
        ]
        output_str = str(output_val)

        all_strs = input_strs + [output_str]

        token_ids: list[int] = []
        all_digit_positions: list[list[int]] = []
        all_digit_abacus: list[list[int]] = []
        for i, num_str in enumerate(all_strs):
            seg_text = segments[i]
            if seg_text:
                seg_ids = self.tokenizer.encode(seg_text, add_special_tokens=False)
            else:
                seg_ids = []
            digit_ids: list[int] = []
            digit_local_pos: list[int] = []
            for di, ch in enumerate(num_str):
                leading_space = (not seg_ids and di == 0) or di > 0
                tok_text = f" {ch}" if leading_space else ch
                tid = self.tokenizer.encode(tok_text, add_special_tokens=False)
                # Point to the actual digit token (last token in encoding).
                # For GPT-2, " 5" is one token so this is len(digit_ids).
                # For Qwen, " 5" is [space, 5] so this is len(digit_ids) + 1.
                digit_local_pos.append(len(digit_ids) + len(tid) - 1)
                digit_ids.extend(tid)
            offset = len(token_ids) + len(seg_ids)
            token_ids.extend(seg_ids)
            digit_positions = [p + offset for p in digit_local_pos]
            token_ids.extend(digit_ids)
            width = len(num_str)
            digit_abacus = compute_abacus_positions(
                list(range(width)), width, training=training, rng=rng
            )
            all_digit_positions.append(digit_positions)
            all_digit_abacus.append(digit_abacus)
        suffix_text = segments[-1]
        if suffix_text:
            token_ids.extend(
                self.tokenizer.encode(suffix_text, add_special_tokens=False)
            )

        out_digit_positions = all_digit_positions[-1]
        input_digit_positions = all_digit_positions[:-1]
        input_digit_abacus = all_digit_abacus[:-1]

        result_token_set: list[int] = []
        seen: set[int] = set()
        for pos in out_digit_positions:
            if pos >= 0 and pos not in seen:
                result_token_set.append(pos)
                seen.add(pos)
        result_positions = result_token_set
        result_token_ids_list = [token_ids[pos] for pos in result_positions]
        # Token span from first to last result digit (inclusive).
        # For GPT-2 this equals len(result_positions) (consecutive single tokens).
        # For Qwen it may be larger due to space tokens between digits.
        num_result_tokens = result_positions[-1] - result_positions[0] + 1

        # Each prediction position is one before the corresponding result digit.
        # This handles both single-token (" 5" in GPT-2) and multi-token
        # (" " + "5" in Qwen) digit encodings.
        prediction_positions = [pos - 1 for pos in result_positions]
        program_mask = [0] * len(token_ids)
        for pos in prediction_positions:
            if 0 <= pos < len(token_ids):
                program_mask[pos] = 1

        token_ids.append(self.tokenizer.eos_token_id)
        attention_mask = [1] * len(token_ids)
        labels = list(token_ids)
        program_mask.append(0)

        assert len(token_ids) <= SEQ_LEN, f"Sample length {len(token_ids)} > {SEQ_LEN}"

        pad = SEQ_LEN - len(token_ids)
        input_ids = token_ids + [self.tokenizer.pad_token_id] * pad
        attention_mask = attention_mask + [0] * pad
        labels = labels + [-100] * pad
        program_mask = program_mask + [0] * pad

        padded_input_pos = []
        padded_input_abacus = []
        padded_input_vals = []
        for gi in range(MAX_INPUT_GROUPS):
            if gi < len(input_digit_positions):
                pos_list = input_digit_positions[gi]
                ab_list = input_digit_abacus[gi]
                padded_input_pos.append(
                    pos_list + [-1] * (MAX_DIGITS_PER_GROUP - len(pos_list))
                )
                padded_input_abacus.append(
                    ab_list + [0] * (MAX_DIGITS_PER_GROUP - len(ab_list))
                )
                padded_input_vals.append(input_vals[gi])
            else:
                padded_input_pos.append([-1] * MAX_DIGITS_PER_GROUP)
                padded_input_abacus.append([0] * MAX_DIGITS_PER_GROUP)
                padded_input_vals.append(-1)

        result_pos_padded = result_positions + [-1] * (
            OUT_WIDTH - len(result_positions)
        )
        result_tid_padded = result_token_ids_list + [-1] * (
            OUT_WIDTH - len(result_token_ids_list)
        )
        pred_pos_padded = prediction_positions + [-1] * (
            OUT_WIDTH - len(prediction_positions)
        )
        out_digits = [int(c) for c in output_str]
        out_digits = out_digits + [-1] * (OUT_WIDTH - len(out_digits))

        # Build split role labels: separate input and output role tensors.
        # input_role_labels: 0=not input, 1–24=input digit (group*3+pos)
        # output_role_labels: 0=not output, 1–6=output digit position (1-indexed)
        input_role_labels_raw = [0] * len(token_ids)
        output_role_labels_raw = [0] * len(token_ids)
        for gi in range(len(input_digit_positions)):
            for pi, pos in enumerate(input_digit_positions[gi]):
                if 0 <= pos < len(input_role_labels_raw):
                    input_role_labels_raw[pos] = 1 + gi * MAX_DIGITS_PER_GROUP + pi
        for oi, pos in enumerate(out_digit_positions):
            if 0 <= pos < len(output_role_labels_raw) and oi < OUT_WIDTH:
                output_role_labels_raw[pos] = 1 + oi  # 1-indexed (0=not output)
        # Pad to SEQ_LEN
        input_role_labels_padded = input_role_labels_raw + [0] * pad
        output_role_labels_padded = output_role_labels_raw + [0] * pad

        # Legacy combined role_labels for backward compat
        role_labels_raw = [0] * len(token_ids)
        for gi in range(len(input_digit_positions)):
            for pi, pos in enumerate(input_digit_positions[gi]):
                if 0 <= pos < len(role_labels_raw):
                    role_labels_raw[pos] = 1 + gi * MAX_DIGITS_PER_GROUP + pi
        for oi, pos in enumerate(out_digit_positions):
            if 0 <= pos < len(role_labels_raw) and oi < OUT_WIDTH:
                role_labels_raw[pos] = 25 + oi
        role_labels_padded = role_labels_raw + [0] * pad

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "program_mask": program_mask,
            "input_positions": [p for group in padded_input_pos for p in group],
            "input_abacus": [a for group in padded_input_abacus for a in group],
            "result_positions": result_pos_padded,
            "result_token_ids": result_tid_padded,
            "prediction_positions": pred_pos_padded,
            "num_result_tokens": num_result_tokens,
            "output_digits": out_digits,
            "is_physics": 1,
            "equation_type": eq_type,
            "input_vals": padded_input_vals,
            "output_val": output_val,
            "role_labels": role_labels_padded,
            "input_role_labels": input_role_labels_padded,
            "output_role_labels": output_role_labels_padded,
        }

    def _tokenize_sci_number(
        self,
        mantissa: int,
        exponent: int,
        preceding_segment_ids: list[int],
        training: bool,
        rng: random.Random,
    ) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
        """Tokenize a number in mantissa+exponent format.

        Returns:
            digit_ids: token IDs for the entire number
            mantissa_positions: sequence positions of mantissa digit tokens (relative to digit_ids start)
            mantissa_abacus: abacus positions for mantissa digits
            exp_positions: sequence positions of exponent digit tokens (relative to digit_ids start)
            exp_abacus: abacus positions for exponent digits
            sign_position: sequence position of sign token (-1 if no sign), relative to digit_ids start
        """
        # Format mantissa (no leading zeros)
        m_str = str(abs(mantissa)) if mantissa != 0 else "0"
        # Format exponent magnitude (no leading zeros)
        e_str = str(abs(exponent)) if exponent != 0 else "0"

        all_token_ids: list[int] = []
        mantissa_positions: list[int] = []
        mantissa_abacus_list: list[int] = []

        # Tokenize mantissa digits
        for di, ch in enumerate(m_str):
            leading_space = (not preceding_segment_ids and di == 0) or di > 0
            tok_text = f" {ch}" if leading_space else ch
            tid = self.tokenizer.encode(tok_text, add_special_tokens=False)
            mantissa_positions.append(len(all_token_ids) + len(tid) - 1)
            all_token_ids.extend(tid)

        m_width = len(m_str)
        mantissa_abacus_list = compute_abacus_positions(
            list(range(m_width)), m_width, training=training, rng=rng
        )

        # Tokenize "e" separator
        e_sep_ids = self.tokenizer.encode(" e", add_special_tokens=False)
        all_token_ids.extend(e_sep_ids)

        # Tokenize sign (only for negative exponents)
        sign_position = -1
        if exponent < 0:
            sign_ids = self.tokenizer.encode(" -", add_special_tokens=False)
            sign_position = len(all_token_ids) + len(sign_ids) - 1
            all_token_ids.extend(sign_ids)

        # Tokenize exponent digits
        exp_positions: list[int] = []
        for di, ch in enumerate(e_str):
            tok_text = f" {ch}"
            tid = self.tokenizer.encode(tok_text, add_special_tokens=False)
            exp_positions.append(len(all_token_ids) + len(tid) - 1)
            all_token_ids.extend(tid)

        e_width = len(e_str)
        exp_abacus = compute_abacus_positions(
            list(range(e_width)), e_width, training=training, rng=rng
        )
        # Offset exponent abacus positions to distinguish from mantissa
        exp_abacus = [a + EXPONENT_ABACUS_OFFSET for a in exp_abacus]

        return all_token_ids, mantissa_positions, mantissa_abacus_list, exp_positions, exp_abacus, sign_position

    def build_sample_sci(
        self,
        rng: random.Random,
        eq_type: int | None = None,
        templates: dict | None = None,
        training: bool = True,
    ) -> dict[str, Any]:
        """Build a training sample using mantissa+exponent (sci) format.

        Same template structure as build_sample but numbers are rendered in
        scientific notation: mantissa digits + "e" + optional sign + exponent digits.
        """
        if eq_type is None:
            eq_type = rng.choice(SCI_EQ_TYPES)

        params = generate_params_sci(rng, eq_type)
        mantissas = params["mantissas"]
        exponents = params["exponents"]
        out_m = params["output_mantissa"]
        out_e = params["output_exponent"]

        if templates is None:
            tpl_list = TRAIN_TEMPLATES[eq_type]
        else:
            tpl_list = templates[eq_type]
        segments = rng.choice(tpl_list)

        n_inputs = len(mantissas)
        assert len(segments) == n_inputs + 2

        # Build token sequence
        token_ids: list[int] = []
        # Per-group: (mantissa_positions, mantissa_abacus, sign_position, exp_positions, exp_abacus)
        input_group_info: list[dict] = []

        for i in range(n_inputs):
            seg_text = segments[i]
            seg_ids = self.tokenizer.encode(seg_text, add_special_tokens=False) if seg_text else []
            offset = len(token_ids) + len(seg_ids)
            token_ids.extend(seg_ids)

            (digit_ids, m_pos, m_abacus, e_pos, e_abacus,
             sign_pos) = self._tokenize_sci_number(
                mantissas[i], exponents[i], seg_ids, training, rng
            )

            # Shift positions by offset
            m_pos_abs = [p + offset for p in m_pos]
            e_pos_abs = [p + offset for p in e_pos]
            sign_pos_abs = (sign_pos + offset) if sign_pos >= 0 else -1

            token_ids.extend(digit_ids)
            input_group_info.append({
                "m_pos": m_pos_abs,
                "m_abacus": m_abacus,
                "sign_pos": sign_pos_abs,
                "e_pos": e_pos_abs,
                "e_abacus": e_abacus,
            })

        # Output number: mantissa + "e" + sign + exponent
        out_seg_text = segments[n_inputs]
        out_seg_ids = self.tokenizer.encode(out_seg_text, add_special_tokens=False) if out_seg_text else []
        out_offset = len(token_ids) + len(out_seg_ids)
        token_ids.extend(out_seg_ids)

        (out_digit_ids, out_m_pos, out_m_abacus, out_e_pos, out_e_abacus,
         out_sign_pos) = self._tokenize_sci_number(
            out_m, out_e, out_seg_ids, training, rng
        )

        out_m_pos_abs = [p + out_offset for p in out_m_pos]
        out_e_pos_abs = [p + out_offset for p in out_e_pos]
        out_sign_pos_abs = (out_sign_pos + out_offset) if out_sign_pos >= 0 else -1

        token_ids.extend(out_digit_ids)

        # Suffix
        suffix_text = segments[-1]
        if suffix_text:
            token_ids.extend(self.tokenizer.encode(suffix_text, add_special_tokens=False))

        # All output digit/sign positions (mantissa + sign + exponent)
        out_all_positions = out_m_pos_abs[:]
        if out_sign_pos_abs >= 0:
            out_all_positions.append(out_sign_pos_abs)
        out_all_positions.extend(out_e_pos_abs)

        # Result positions = output token positions
        result_positions = []
        seen: set[int] = set()
        for pos in out_all_positions:
            if pos >= 0 and pos not in seen:
                result_positions.append(pos)
                seen.add(pos)

        result_token_ids_list = [token_ids[pos] for pos in result_positions]
        num_result_tokens = result_positions[-1] - result_positions[0] + 1 if result_positions else 0

        # Prediction positions: one before each result digit
        prediction_positions = [pos - 1 for pos in result_positions]
        program_mask = [0] * len(token_ids)
        for pos in prediction_positions:
            if 0 <= pos < len(token_ids):
                program_mask[pos] = 1

        token_ids.append(self.tokenizer.eos_token_id)
        attention_mask = [1] * len(token_ids)
        labels = list(token_ids)
        program_mask.append(0)

        assert len(token_ids) <= SEQ_LEN, f"Sci sample length {len(token_ids)} > {SEQ_LEN}"

        pad = SEQ_LEN - len(token_ids)
        input_ids = token_ids + [self.tokenizer.pad_token_id] * pad
        attention_mask = attention_mask + [0] * pad
        labels = labels + [-100] * pad
        program_mask = program_mask + [0] * pad

        # Build padded input positions and abacus arrays
        # Layout per group: [mantissa_0..8, sign, exponent_0..8] = 19 positions
        padded_input_pos = []
        padded_input_abacus = []
        padded_input_vals = []  # store (mantissa, exponent) as flat values
        for gi in range(SCI_MAX_INPUT_GROUPS):
            group_pos = [-1] * SCI_DIGITS_PER_GROUP
            group_abacus = [0] * SCI_DIGITS_PER_GROUP
            if gi < len(input_group_info):
                info = input_group_info[gi]
                # Mantissa positions (right-aligned in slots 0..MAX_MANTISSA_DIGITS-1)
                for mi, (pos, ab) in enumerate(zip(info["m_pos"], info["m_abacus"])):
                    group_pos[mi] = pos
                    group_abacus[mi] = ab
                # Sign position at slot MAX_MANTISSA_DIGITS
                if info["sign_pos"] >= 0:
                    group_pos[MAX_MANTISSA_DIGITS] = info["sign_pos"]
                    group_abacus[MAX_MANTISSA_DIGITS] = 0  # sign has no significance
                # Exponent positions (right-aligned in slots MAX_MANTISSA_DIGITS+1..18)
                exp_start = MAX_MANTISSA_DIGITS + EXPONENT_SIGN
                for ei, (pos, ab) in enumerate(zip(info["e_pos"], info["e_abacus"])):
                    group_pos[exp_start + ei] = pos
                    group_abacus[exp_start + ei] = ab
            padded_input_pos.append(group_pos)
            padded_input_abacus.append(group_abacus)
            if gi < len(mantissas):
                padded_input_vals.append(mantissas[gi])
            else:
                padded_input_vals.append(-1)

        # Output positions: same layout as input groups
        out_pos_padded = [-1] * SCI_OUT_WIDTH
        for mi, pos in enumerate(out_m_pos_abs):
            if mi < SCI_OUT_MANTISSA:
                out_pos_padded[mi] = pos
        if out_sign_pos_abs >= 0:
            out_pos_padded[MAX_MANTISSA_DIGITS] = out_sign_pos_abs
        exp_start = MAX_MANTISSA_DIGITS + EXPONENT_SIGN
        for ei, pos in enumerate(out_e_pos_abs):
            if ei < MAX_EXPONENT_DIGITS:
                out_pos_padded[exp_start + ei] = pos

        # Output digits: mantissa digits + sign flag + exponent digits
        m_str = str(abs(out_m)) if out_m != 0 else "0"
        e_str = str(abs(out_e)) if out_e != 0 else "0"
        out_digits = [-1] * SCI_OUT_WIDTH
        for di, ch in enumerate(m_str):
            if di < SCI_OUT_MANTISSA:
                out_digits[di] = int(ch)
        # Sign: 1 for negative, 0 for non-negative
        out_digits[MAX_MANTISSA_DIGITS] = 1 if out_e < 0 else 0
        for di, ch in enumerate(e_str):
            if di < MAX_EXPONENT_DIGITS:
                out_digits[exp_start + di] = int(ch)

        result_pos_padded = result_positions + [-1] * (SCI_OUT_WIDTH - len(result_positions))
        result_tid_padded = result_token_ids_list + [-1] * (SCI_OUT_WIDTH - len(result_token_ids_list))
        pred_pos_padded = prediction_positions + [-1] * (SCI_OUT_WIDTH - len(prediction_positions))

        # Build role labels
        input_role_labels_raw = [0] * len(token_ids)
        output_role_labels_raw = [0] * len(token_ids)
        for gi, info in enumerate(input_group_info):
            base = gi * SCI_DIGITS_PER_GROUP
            for mi, pos in enumerate(info["m_pos"]):
                if 0 <= pos < len(input_role_labels_raw):
                    input_role_labels_raw[pos] = 1 + base + mi
            if info["sign_pos"] >= 0 and info["sign_pos"] < len(input_role_labels_raw):
                input_role_labels_raw[info["sign_pos"]] = 1 + base + MAX_MANTISSA_DIGITS
            for ei, pos in enumerate(info["e_pos"]):
                if 0 <= pos < len(input_role_labels_raw):
                    input_role_labels_raw[pos] = 1 + base + MAX_MANTISSA_DIGITS + EXPONENT_SIGN + ei

        for mi, pos in enumerate(out_m_pos_abs):
            if 0 <= pos < len(output_role_labels_raw) and mi < SCI_OUT_MANTISSA:
                output_role_labels_raw[pos] = 1 + mi
        if out_sign_pos_abs >= 0 and out_sign_pos_abs < len(output_role_labels_raw):
            output_role_labels_raw[out_sign_pos_abs] = 1 + MAX_MANTISSA_DIGITS
        for ei, pos in enumerate(out_e_pos_abs):
            if 0 <= pos < len(output_role_labels_raw) and ei < MAX_EXPONENT_DIGITS:
                output_role_labels_raw[pos] = 1 + MAX_MANTISSA_DIGITS + EXPONENT_SIGN + ei

        input_role_labels_padded = input_role_labels_raw + [0] * pad
        output_role_labels_padded = output_role_labels_raw + [0] * pad

        # Store exponent values alongside mantissa values
        padded_exponent_vals = []
        for gi in range(SCI_MAX_INPUT_GROUPS):
            if gi < len(exponents):
                padded_exponent_vals.append(exponents[gi])
            else:
                padded_exponent_vals.append(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "program_mask": program_mask,
            "input_positions": [p for group in padded_input_pos for p in group],
            "input_abacus": [a for group in padded_input_abacus for a in group],
            "result_positions": result_pos_padded,
            "result_token_ids": result_tid_padded,
            "prediction_positions": pred_pos_padded,
            "num_result_tokens": num_result_tokens,
            "output_digits": out_digits,
            "is_physics": 1,
            "equation_type": eq_type,
            "input_vals": padded_input_vals,
            "input_exponents": padded_exponent_vals,
            "output_mantissa": out_m,
            "output_exponent": out_e,
            "output_val": out_m,  # backward compat
            "role_labels": [0] * SEQ_LEN,  # not used for sci format
            "input_role_labels": input_role_labels_padded,
            "output_role_labels": output_role_labels_padded,
            "sci_format": 1,
        }


# Map word problem program_template strings to physics equation type integers.
WP_TEMPLATE_TO_EQ_TYPE = {
    "v=u+at": EQ_V_UAT,
    "s=ut+0.5at^2": EQ_S_UAT,
    "F=ma": EQ_FMA,
    "p=mv": EQ_PMV,
    "W=Fd": EQ_WFD,
    "P=W/t": EQ_PWT,
    "Q=mcΔT": EQ_QMCDT,
    "Q=mL": EQ_QML,
    "V=IR": EQ_VIR,
    "P=VI": EQ_PVI,
    "buoyancy": EQ_BUOYANCY,
    "hydrostatic_pressure": EQ_HYDROSTATIC,
    "thin_lens": EQ_THIN_LENS,
    "malus_law": EQ_MALUS,
    "double_slit": EQ_DOUBLE_SLIT,
}

SUPPORTED_WP_TEMPLATES = set(WP_TEMPLATE_TO_EQ_TYPE.keys())


def build_real_wp_sample(
    tokenizer: PreTrainedTokenizerBase,
    record: dict[str, Any],
    eq_type: int,
) -> dict[str, Any]:
    """Build a physics-compatible sample from a real word problem record.

    Sets ``is_physics=True`` with the correct ``equation_type`` so the router
    learns to classify real physics text.  Solver-related fields are dummy
    values — the solver cannot process free-form numbers — so these examples
    must be tagged ``solver_eligible=False`` at batch level.
    """
    question = str(record["question"])
    answer_text = str(record.get("answer_text", str(record["answer_value"])))

    q_ids = tokenizer.encode(f"Problem:\n{question}\nAnswer:", add_special_tokens=False)
    a_ids = tokenizer.encode(f" {answer_text}", add_special_tokens=False)
    eos = tokenizer.eos_token_id

    # Truncate question if it doesn't fit
    max_q = SEQ_LEN - len(a_ids) - 1
    if len(q_ids) > max_q:
        q_ids = q_ids[:max(max_q, 1)]

    token_ids = q_ids + a_ids + [eos]

    # program_mask: mark positions that predict answer tokens (for focus_loss)
    answer_start = len(q_ids)
    program_mask = [0] * len(token_ids)
    for i in range(len(a_ids)):
        pos = answer_start - 1 + i
        if 0 <= pos < len(program_mask):
            program_mask[pos] = 1

    attention_mask = [1] * len(token_ids)
    labels = list(token_ids)

    pad = SEQ_LEN - len(token_ids)
    if pad < 0:
        # Shouldn't happen after truncation, but guard anyway
        token_ids = token_ids[:SEQ_LEN]
        attention_mask = [1] * SEQ_LEN
        labels = token_ids[:]
        program_mask = program_mask[:SEQ_LEN]
        pad = 0

    input_ids = token_ids + [tokenizer.pad_token_id] * pad
    attention_mask = attention_mask + [0] * pad
    labels = labels + [-100] * pad
    program_mask = program_mask + [0] * pad

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": program_mask,
        "input_positions": [-1] * INPUT_POS_SIZE,
        "input_abacus": [0] * INPUT_POS_SIZE,
        "result_positions": [-1] * OUT_WIDTH,
        "result_token_ids": [-1] * OUT_WIDTH,
        "prediction_positions": [-1] * OUT_WIDTH,
        "num_result_tokens": 0,
        "output_digits": [-1] * OUT_WIDTH,
        "is_physics": 1,
        "equation_type": eq_type,
        "input_vals": [-1] * MAX_INPUT_GROUPS,
        "output_val": -1,
        "role_labels": [0] * SEQ_LEN,
        "input_role_labels": [0] * SEQ_LEN,
        "output_role_labels": [0] * SEQ_LEN,
    }


def build_real_wp_sample_sci(
    tokenizer: PreTrainedTokenizerBase,
    record: dict[str, Any],
    eq_type: int,
) -> dict[str, Any]:
    """Build a sci-format physics sample from a real word problem record.

    Same as build_real_wp_sample but with sci-format tensor sizes.
    """
    question = str(record["question"])
    answer_text = str(record.get("answer_text", str(record["answer_value"])))

    q_ids = tokenizer.encode(f"Problem:\n{question}\nAnswer:", add_special_tokens=False)
    a_ids = tokenizer.encode(f" {answer_text}", add_special_tokens=False)
    eos = tokenizer.eos_token_id

    max_q = SEQ_LEN - len(a_ids) - 1
    if len(q_ids) > max_q:
        q_ids = q_ids[:max(max_q, 1)]

    token_ids = q_ids + a_ids + [eos]

    answer_start = len(q_ids)
    program_mask = [0] * len(token_ids)
    for i in range(len(a_ids)):
        pos = answer_start - 1 + i
        if 0 <= pos < len(program_mask):
            program_mask[pos] = 1

    attention_mask = [1] * len(token_ids)
    labels = list(token_ids)

    pad = SEQ_LEN - len(token_ids)
    if pad < 0:
        token_ids = token_ids[:SEQ_LEN]
        attention_mask = [1] * SEQ_LEN
        labels = token_ids[:]
        program_mask = program_mask[:SEQ_LEN]
        pad = 0

    input_ids = token_ids + [tokenizer.pad_token_id] * pad
    attention_mask = attention_mask + [0] * pad
    labels = labels + [-100] * pad
    program_mask = program_mask + [0] * pad

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": program_mask,
        "input_positions": [-1] * SCI_INPUT_POS_SIZE,
        "input_abacus": [0] * SCI_INPUT_POS_SIZE,
        "result_positions": [-1] * SCI_OUT_WIDTH,
        "result_token_ids": [-1] * SCI_OUT_WIDTH,
        "prediction_positions": [-1] * SCI_OUT_WIDTH,
        "num_result_tokens": 0,
        "output_digits": [-1] * SCI_OUT_WIDTH,
        "is_physics": 1,
        "equation_type": eq_type,
        "input_vals": [-1] * SCI_MAX_INPUT_GROUPS,
        "input_exponents": [0] * SCI_MAX_INPUT_GROUPS,
        "output_mantissa": -1,
        "output_exponent": 0,
        "output_val": -1,
        "input_role_labels": [0] * SEQ_LEN,
        "output_role_labels": [0] * SEQ_LEN,
        "sci_format": 1,
    }


def build_language_example(chunk: torch.Tensor) -> dict[str, Any]:
    return {
        "input_ids": chunk.tolist(),
        "attention_mask": [1] * SEQ_LEN,
        "labels": chunk.clone().tolist(),
        "program_mask": [0] * SEQ_LEN,
        "input_positions": [-1] * INPUT_POS_SIZE,
        "input_abacus": [0] * INPUT_POS_SIZE,
        "result_positions": [-1] * OUT_WIDTH,
        "result_token_ids": [-1] * OUT_WIDTH,
        "prediction_positions": [-1] * OUT_WIDTH,
        "num_result_tokens": 0,
        "output_digits": [-1] * OUT_WIDTH,
        "is_physics": 0,
        "equation_type": -1,
        "input_vals": [-1] * MAX_INPUT_GROUPS,
        "output_val": -1,
        "role_labels": [0] * SEQ_LEN,
        "input_role_labels": [0] * SEQ_LEN,
        "output_role_labels": [0] * SEQ_LEN,
    }


def collate_examples(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    for key in ("input_ids", "attention_mask", "labels", "program_mask"):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    for key in (
        "input_positions", "input_abacus",
        "result_positions", "result_token_ids", "prediction_positions",
    ):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    batch["num_result_tokens"] = torch.tensor([e["num_result_tokens"] for e in examples], dtype=torch.long)
    batch["output_digits"] = torch.tensor([e["output_digits"] for e in examples], dtype=torch.long)
    batch["is_physics"] = torch.tensor([e["is_physics"] for e in examples], dtype=torch.bool)
    batch["equation_type"] = torch.tensor([e["equation_type"] for e in examples], dtype=torch.long)
    batch["input_vals"] = torch.tensor([e["input_vals"] for e in examples], dtype=torch.long)
    batch["output_val"] = torch.tensor([e["output_val"] for e in examples], dtype=torch.long)
    batch["role_labels"] = torch.tensor([e["role_labels"] for e in examples], dtype=torch.long)
    batch["input_role_labels"] = torch.tensor([e["input_role_labels"] for e in examples], dtype=torch.long)
    batch["output_role_labels"] = torch.tensor([e["output_role_labels"] for e in examples], dtype=torch.long)
    return batch


def collate_sci_examples(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Collate sci-format examples into a batch tensor dict."""
    batch: dict[str, torch.Tensor] = {}
    for key in ("input_ids", "attention_mask", "labels", "program_mask"):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    for key in (
        "input_positions", "input_abacus",
        "result_positions", "result_token_ids", "prediction_positions",
    ):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    batch["num_result_tokens"] = torch.tensor([e["num_result_tokens"] for e in examples], dtype=torch.long)
    batch["output_digits"] = torch.tensor([e["output_digits"] for e in examples], dtype=torch.long)
    batch["is_physics"] = torch.tensor([e["is_physics"] for e in examples], dtype=torch.bool)
    batch["equation_type"] = torch.tensor([e["equation_type"] for e in examples], dtype=torch.long)
    batch["input_vals"] = torch.tensor([e["input_vals"] for e in examples], dtype=torch.long)
    batch["input_exponents"] = torch.tensor([e["input_exponents"] for e in examples], dtype=torch.long)
    batch["output_mantissa"] = torch.tensor([e.get("output_mantissa", -1) for e in examples], dtype=torch.long)
    batch["output_exponent"] = torch.tensor([e.get("output_exponent", 0) for e in examples], dtype=torch.long)
    batch["output_val"] = torch.tensor([e.get("output_val", -1) for e in examples], dtype=torch.long)
    batch["input_role_labels"] = torch.tensor([e["input_role_labels"] for e in examples], dtype=torch.long)
    batch["output_role_labels"] = torch.tensor([e["output_role_labels"] for e in examples], dtype=torch.long)
    return batch


def build_sci_language_example(chunk: torch.Tensor) -> dict[str, Any]:
    """Build a language-only example with sci-format tensor sizes."""
    return {
        "input_ids": chunk.tolist(),
        "attention_mask": [1] * SEQ_LEN,
        "labels": chunk.clone().tolist(),
        "program_mask": [0] * SEQ_LEN,
        "input_positions": [-1] * SCI_INPUT_POS_SIZE,
        "input_abacus": [0] * SCI_INPUT_POS_SIZE,
        "result_positions": [-1] * SCI_OUT_WIDTH,
        "result_token_ids": [-1] * SCI_OUT_WIDTH,
        "prediction_positions": [-1] * SCI_OUT_WIDTH,
        "num_result_tokens": 0,
        "output_digits": [-1] * SCI_OUT_WIDTH,
        "is_physics": 0,
        "equation_type": -1,
        "input_vals": [-1] * SCI_MAX_INPUT_GROUPS,
        "input_exponents": [0] * SCI_MAX_INPUT_GROUPS,
        "output_mantissa": -1,
        "output_exponent": 0,
        "output_val": -1,
        "input_role_labels": [0] * SEQ_LEN,
        "output_role_labels": [0] * SEQ_LEN,
        "sci_format": 1,
    }


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


class PhysicsMixedBatchGenerator:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        language_chunks: torch.Tensor,
        target_fraction: float,
        seed: int,
    ):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.encoder = PhysicsDataEncoder(tokenizer)
        probe = [
            sum(self.encoder.build_sample(random.Random(seed + i))["attention_mask"])
            for i in range(64)
        ]
        avg_tokens = int(np.mean(probe))
        numerator = target_fraction * SEQ_LEN
        denominator = avg_tokens + target_fraction * (SEQ_LEN - avg_tokens)
        self.prob = max(0.0, min(1.0, numerator / denominator))

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        examples = []
        for _ in range(batch_size):
            if self.rng.random() < self.prob:
                examples.append(self.encoder.build_sample(self.rng, training=True))
            else:
                examples.append(build_language_example(self.language_source.next_chunk()))
        return collate_examples(examples)


def build_language_only_batch(
    input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
) -> dict[str, torch.Tensor]:
    bs = input_ids.shape[0]
    seq = input_ids.shape[1]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": torch.zeros_like(input_ids),
        "input_positions": torch.full((bs, INPUT_POS_SIZE), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, INPUT_POS_SIZE), dtype=torch.long),
        "result_positions": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "result_token_ids": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "prediction_positions": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "num_result_tokens": torch.zeros(bs, dtype=torch.long),
        "output_digits": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "is_physics": torch.zeros(bs, dtype=torch.bool),
        "equation_type": torch.full((bs,), -1, dtype=torch.long),
        "input_vals": torch.full((bs, MAX_INPUT_GROUPS), -1, dtype=torch.long),
        "output_val": torch.full((bs,), -1, dtype=torch.long),
        "role_labels": torch.zeros((bs, seq), dtype=torch.long),
        "input_role_labels": torch.zeros((bs, seq), dtype=torch.long),
        "output_role_labels": torch.zeros((bs, seq), dtype=torch.long),
    }


def build_generation_batch(
    tokenizer: PreTrainedTokenizerBase,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    max_len = max(len(s) for s in sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    for ex, seq in zip(examples, sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        m = [0] * max_len
        for p in ex["prediction_positions"]:
            pv = int(p) if not isinstance(p, int) else p
            if 0 <= pv < cur:
                m[pv] = 1
        mask_rows.append(m)
    batch = {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "input_positions": torch.tensor([e["input_positions"] for e in examples], dtype=torch.long),
        "input_abacus": torch.tensor([e["input_abacus"] for e in examples], dtype=torch.long),
        "result_positions": torch.tensor([e["result_positions"] for e in examples], dtype=torch.long),
        "result_token_ids": torch.tensor([e["result_token_ids"] for e in examples], dtype=torch.long),
        "prediction_positions": torch.tensor([e["prediction_positions"] for e in examples], dtype=torch.long),
        "num_result_tokens": torch.tensor([e["num_result_tokens"] for e in examples], dtype=torch.long),
        "output_digits": torch.tensor([e["output_digits"] for e in examples], dtype=torch.long),
        "is_physics": torch.tensor([e["is_physics"] for e in examples], dtype=torch.bool),
        "equation_type": torch.tensor([e["equation_type"] for e in examples], dtype=torch.long),
        "input_vals": torch.tensor([e["input_vals"] for e in examples], dtype=torch.long),
        "output_val": torch.tensor([e["output_val"] for e in examples], dtype=torch.long),
        "role_labels": torch.tensor([e["role_labels"][:max_len] + [0] * max(0, max_len - len(e["role_labels"])) for e in examples], dtype=torch.long),
        "input_role_labels": torch.tensor([e["input_role_labels"][:max_len] + [0] * max(0, max_len - len(e["input_role_labels"])) for e in examples], dtype=torch.long),
        "output_role_labels": torch.tensor([e["output_role_labels"][:max_len] + [0] * max(0, max_len - len(e["output_role_labels"])) for e in examples], dtype=torch.long),
    }
    return batch


def build_generation_batch_inference(
    tokenizer: PreTrainedTokenizerBase,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    """Build a generation batch with NO ground truth metadata — for inference-only eval.

    Only provides input_ids, attention_mask, labels, and is_physics=True.
    The learned detectors (EquationRouter, TokenRoleNet) produce all other
    metadata autonomously.
    """
    max_len = max(len(s) for s in sequences)
    input_rows, attn_rows, label_rows = [], [], []
    for ex, seq in zip(examples, sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
    bs = len(examples)
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "is_physics": torch.ones(bs, dtype=torch.bool),
    }


EVAL_BATCH_SIZE = 64


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module, chunks: torch.Tensor, device: torch.device
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(chunks), EVAL_BATCH_SIZE):
        bc = chunks[start : start + EVAL_BATCH_SIZE]
        batch = build_language_only_batch(bc, torch.ones_like(bc), bc.clone())
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()
        ):
            outputs = model(batch)
        valid = int((batch["labels"] != -100).sum().item())
        total_loss += float(outputs.loss.item()) * valid
        total_tokens += valid
    return math.exp(total_loss / max(total_tokens, 1))


@torch.no_grad()
def evaluate_physics(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    num_examples: int,
    eq_type: int,
    seed: int,
    templates: dict | None = None,
    inference_only: bool = False,
    tolerance: int = 0,
) -> dict[str, Any]:
    """Evaluate physics accuracy via autoregressive generation.

    Args:
        inference_only: If True, use ``build_generation_batch_inference``
            (no ground truth metadata) and switch the model to inference mode.
            Otherwise use the original ground truth-assisted generation.
        tolerance: If > 0, accept predictions within ±tolerance of the
            expected integer value (handles PWL rounding on last digit).
    """
    model.eval()

    encoder = PhysicsDataEncoder(tokenizer)
    rng = random.Random(seed)
    exact = 0
    digit_correct = 0
    digit_total = 0

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        pending.append(
            encoder.build_sample(
                rng, eq_type=eq_type, templates=templates, training=False
            )
        )
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_physics_batch(model, tokenizer, device, pending, inference_only, tolerance=tolerance)
            exact += r["exact"]
            digit_correct += r["digit_correct"]
            digit_total += r["digit_total"]
            pending = []
    if pending:
        r = _eval_physics_batch(model, tokenizer, device, pending, inference_only)
        exact += r["exact"]
        digit_correct += r["digit_correct"]
        digit_total += r["digit_total"]

    return {
        "exact_match": exact / max(num_examples, 1),
        "digit_accuracy": digit_correct / max(digit_total, 1),
    }


@torch.no_grad()
def evaluate_router_accuracy(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    num_examples: int,
    seed: int,
) -> float:
    """Evaluate equation router accuracy on a mix of all equations + language."""
    from embedded_programs.models.physics.physics_model import PhysicsHybridGPT2LM
    if not isinstance(model, PhysicsHybridGPT2LM):
        return 0.0
    model.eval()
    encoder = PhysicsDataEncoder(tokenizer)
    lang_source = None
    rng = random.Random(seed)
    correct = 0
    total = 0

    for i in range(num_examples):
        eq = rng.choice(ALL_EQ_TYPES)
        ex = encoder.build_sample(rng, eq_type=eq, training=False)
        batch = collate_examples([ex])
        batch = move_batch(batch, device)
        # Run a forward pass to get router logits
        context = {
            "is_physics": batch["is_physics"],
            "attention_mask": batch["attention_mask"],
            "program_mask": batch["program_mask"],
            "input_positions": batch["input_positions"],
            "input_abacus": batch["input_abacus"],
            "prediction_positions": batch["prediction_positions"],
            "equation_type": batch["equation_type"],
        }
        model.solver_state = {}
        model.encoder_wrapper.set_context(context, model.solver_state)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=None, use_cache=False)

        if model.encoder.last_router_logits is not None:
            pred = model.encoder.last_router_logits.argmax(dim=-1).item()
            target = eq + 1  # eq_type 0–14 → class 1–15
            correct += int(pred == target)
            total += 1

    return correct / max(total, 1)


def _eval_physics_batch(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    pending: list[dict],
    inference_only: bool = False,
    tolerance: int = 0,
) -> dict:
    exact = 0
    digit_correct = 0
    digit_total = 0

    max_result_tokens = max(e["num_result_tokens"] for e in pending)
    per_sample_tokens = [e["num_result_tokens"] for e in pending]
    first_result_positions = [
        next(p for p in e["result_positions"] if p >= 0) for e in pending
    ]
    sequences = [e["input_ids"][:frp] for e, frp in zip(pending, first_result_positions)]
    generated: list[list[int]] = [[] for _ in pending]

    for step in range(max_result_tokens):
        if inference_only:
            batch = build_generation_batch_inference(tokenizer, pending, sequences)
        else:
            batch = build_generation_batch(tokenizer, pending, sequences)
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()
        ):
            logits = model(batch).logits.detach().float().cpu()
        lengths = batch["attention_mask"].sum(dim=1).cpu().tolist()
        for ri, cl in enumerate(lengths):
            if step < per_sample_tokens[ri]:
                nt = int(torch.argmax(logits[ri, cl - 1]).item())
                sequences[ri].append(nt)
                generated[ri].append(nt)

    for ri, ex in enumerate(pending):
        preds = generated[ri]
        pred_text = tokenizer.decode(preds)
        pred_digits = [int(c) for c in pred_text if c.isdigit()]
        expected_digits = [d for d in ex["output_digits"] if d >= 0]

        if len(pred_digits) >= len(expected_digits):
            pred_digits = pred_digits[: len(expected_digits)]
        else:
            pred_digits = pred_digits + [-1] * (len(expected_digits) - len(pred_digits))

        cd = sum(int(p == e) for p, e in zip(pred_digits, expected_digits))
        if tolerance > 0 and len(expected_digits) > 0:
            # Check if prediction is within ±tolerance of expected (last-digit rounding)
            pred_val = 0
            exp_val = 0
            for d in pred_digits:
                pred_val = pred_val * 10 + (d if d >= 0 else 0)
            for d in expected_digits:
                exp_val = exp_val * 10 + d
            is_exact = abs(pred_val - exp_val) <= tolerance
        else:
            is_exact = cd == len(expected_digits)
        exact += int(is_exact)
        digit_correct += cd
        digit_total += len(expected_digits)

    return {"exact": exact, "digit_correct": digit_correct, "digit_total": digit_total}


# ---------------------------------------------------------------------------
# Sci-format evaluation (shared between GPT-2 and Qwen)
# ---------------------------------------------------------------------------


def _build_sci_generation_batch(
    tokenizer: PreTrainedTokenizerBase,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    """Build a generation batch with full ground truth metadata for sci format."""
    max_len = max(len(s) for s in sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    for ex, seq in zip(examples, sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        m = [0] * max_len
        for p in ex["prediction_positions"]:
            pv = int(p) if not isinstance(p, int) else p
            if 0 <= pv < cur:
                m[pv] = 1
        mask_rows.append(m)
    batch = {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "input_positions": torch.tensor([e["input_positions"] for e in examples], dtype=torch.long),
        "input_abacus": torch.tensor([e["input_abacus"] for e in examples], dtype=torch.long),
        "result_positions": torch.tensor([e["result_positions"] for e in examples], dtype=torch.long),
        "result_token_ids": torch.tensor([e["result_token_ids"] for e in examples], dtype=torch.long),
        "prediction_positions": torch.tensor([e["prediction_positions"] for e in examples], dtype=torch.long),
        "num_result_tokens": torch.tensor([e["num_result_tokens"] for e in examples], dtype=torch.long),
        "output_digits": torch.tensor([e["output_digits"] for e in examples], dtype=torch.long),
        "is_physics": torch.tensor([e["is_physics"] for e in examples], dtype=torch.bool),
        "equation_type": torch.tensor([e["equation_type"] for e in examples], dtype=torch.long),
        "input_vals": torch.tensor([e["input_vals"] for e in examples], dtype=torch.long),
        "input_exponents": torch.tensor([e.get("input_exponents", [0] * 4) for e in examples], dtype=torch.long),
        "output_val": torch.tensor([e.get("output_val", -1) for e in examples], dtype=torch.long),
        "input_role_labels": torch.tensor([e["input_role_labels"][:max_len] + [0] * max(0, max_len - len(e["input_role_labels"])) for e in examples], dtype=torch.long),
        "output_role_labels": torch.tensor([e["output_role_labels"][:max_len] + [0] * max(0, max_len - len(e["output_role_labels"])) for e in examples], dtype=torch.long),
    }
    return batch


def _parse_sci_from_text(text: str) -> tuple[int, int]:
    """Parse mantissa and exponent from generated sci-format text.

    Handles text like '1 7 0 3 0 e - 1' → (17030, -1).
    Returns (mantissa, exponent). Falls back to (0, 0) on parse failure.
    """
    _ASCII_DIGITS = set('0123456789')
    parts = text.lower().split('e')
    if len(parts) < 2:
        digits = [c for c in parts[0] if c in _ASCII_DIGITS]
        m = int(''.join(digits)) if digits else 0
        return m, 0

    m_text = parts[0]
    e_text = parts[1]

    m_digits = [c for c in m_text if c in _ASCII_DIGITS]
    mantissa = int(''.join(m_digits)) if m_digits else 0

    e_negative = '-' in e_text
    e_digits = [c for c in e_text if c in _ASCII_DIGITS]
    exponent = int(''.join(e_digits)) if e_digits else 0
    if e_negative:
        exponent = -exponent

    return mantissa, exponent


@torch.no_grad()
def _eval_sci_batch(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    pending: list[dict],
) -> dict:
    exact = 0
    total = len(pending)

    max_result_tokens = max(e["num_result_tokens"] for e in pending)
    per_sample_tokens = [e["num_result_tokens"] for e in pending]
    first_result_positions = [
        next(p for p in e["result_positions"] if p >= 0) for e in pending
    ]
    sequences = [e["input_ids"][:frp] for e, frp in zip(pending, first_result_positions)]
    generated: list[list[int]] = [[] for _ in pending]

    for step in range(max_result_tokens):
        batch = _build_sci_generation_batch(tokenizer, pending, sequences)
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(batch).logits.detach().float().cpu()
        lengths = batch["attention_mask"].sum(dim=1).cpu().tolist()
        for ri, cl in enumerate(lengths):
            if step < per_sample_tokens[ri]:
                nt = int(torch.argmax(logits[ri, cl - 1]).item())
                sequences[ri].append(nt)
                generated[ri].append(nt)

    for ri, ex in enumerate(pending):
        preds = generated[ri]
        pred_text = tokenizer.decode(preds)
        pred_m, pred_e = _parse_sci_from_text(pred_text)

        expected_m = ex.get("output_mantissa", -1)
        expected_e = ex.get("output_exponent", 0)

        if pred_m == expected_m and pred_e == expected_e:
            exact += 1

    return {"exact": exact, "total": total}


@torch.no_grad()
def evaluate_physics_sci(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    num_examples: int,
    eq_type: int,
    seed: int,
    templates: dict | None = None,
) -> dict[str, Any]:
    """Evaluate sci-format physics accuracy via autoregressive generation."""
    model.eval()
    encoder_data = PhysicsDataEncoder(tokenizer)
    rng = random.Random(seed)
    exact = 0
    total = 0

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        pending.append(
            encoder_data.build_sample_sci(rng, eq_type=eq_type, templates=templates, training=False)
        )
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_sci_batch(model, tokenizer, device, pending)
            exact += r["exact"]
            total += r["total"]
            pending = []
    if pending:
        r = _eval_sci_batch(model, tokenizer, device, pending)
        exact += r["exact"]
        total += r["total"]

    return {
        "exact_match": exact / max(total, 1),
    }


# ---------------------------------------------------------------------------
# Real word problem evaluation
# ---------------------------------------------------------------------------


def _parse_numeric_from_text(text: str) -> float | None:
    """Extract a numeric value from generated text.

    Handles integers, decimals, and scientific notation (e.g., '3.14', '1.2e5').
    Returns None if no number found.
    """
    import re
    # Try to find a number pattern (possibly negative, with decimal, optional exponent)
    m = re.search(r'-?\d+\.?\d*(?:[eE][+-]?\d+)?', text.replace(' ', ''))
    if m:
        try:
            return float(m.group())
        except ValueError:
            pass
    return None


@torch.no_grad()
def evaluate_real_wp(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    wp_records: list[dict[str, Any]],
    max_gen_tokens: int = 20,
    rel_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Evaluate on real word problems from desimfj/PHYSICS.

    For each record: tokenize the problem text, autoregressively generate
    answer tokens, parse numeric output, compare to ground truth answer_value
    with relative tolerance.

    Returns:
        dict with "exact_match", "count", "per_template" breakdown.
    """
    model.eval()
    correct = 0
    total = 0
    per_template: dict[str, dict[str, int]] = {}

    for record in wp_records:
        question = str(record["question"])
        expected = float(record["answer_value"])
        template = record.get("program_template", "unknown")

        if template not in per_template:
            per_template[template] = {"correct": 0, "total": 0}

        # Build prompt
        prompt_text = f"Problem:\n{question}\nAnswer:"
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

        # Truncate if needed
        if len(prompt_ids) > SEQ_LEN - max_gen_tokens:
            prompt_ids = prompt_ids[:SEQ_LEN - max_gen_tokens]

        generated_ids: list[int] = []
        sequence = list(prompt_ids)

        for _step in range(max_gen_tokens):
            input_ids = torch.tensor([sequence], dtype=torch.long, device=device)
            attn_mask = torch.ones_like(input_ids)
            batch = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "labels": torch.full_like(input_ids, -100),
                "is_physics": torch.tensor([True], dtype=torch.bool, device=device),
                "equation_type": torch.tensor([-1], dtype=torch.long, device=device),
            }
            with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                logits = model(batch).logits
            next_token = int(logits[0, -1].argmax().item())
            if next_token == tokenizer.eos_token_id:
                break
            sequence.append(next_token)
            generated_ids.append(next_token)

        # Parse generated answer
        gen_text = tokenizer.decode(generated_ids)
        pred_val = _parse_numeric_from_text(gen_text)

        # Compare with tolerance
        is_correct = False
        if pred_val is not None and expected != 0:
            is_correct = abs(pred_val - expected) / abs(expected) <= rel_tolerance
        elif pred_val is not None and expected == 0:
            is_correct = abs(pred_val) < 1e-6

        if is_correct:
            correct += 1
            per_template[template]["correct"] += 1
        total += 1
        per_template[template]["total"] += 1

    return {
        "exact_match": correct / max(total, 1),
        "count": total,
        "per_template": per_template,
    }
