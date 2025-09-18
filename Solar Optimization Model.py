import pyomo.environ as pyo
import pandas as pd

# Sets
J = ['AB-South','QC-South','SK','MB','ON-East','NS','BC','NL','PEI','NB']
M = ['Calgary','Winnipeg','Toronto','Montreal']
S = ['s1']
K = ['k1','k2']

# Costs and subsidies
f = {'AB-South':2.2e6,'QC-South':2.4e6,'SK':2.0e6,'MB':2.0e6,'ON-East':2.5e6,'NS':1.8e6,
     'BC':2.3e6,'NL':1.9e6,'PEI':1.7e6,'NB':2.0e6}
c = {'AB-South':1.35e6,'QC-South':1.38e6,'SK':1.32e6,'MB':1.30e6,'ON-East':1.40e6,'NS':1.28e6,
     'BC':1.33e6,'NL':1.25e6,'PEI':1.20e6,'NB':1.30e6}
Ssub = {'AB-South':0.35,'QC-South':0.30,'SK':0.30,'MB':0.30,'ON-East':0.30,'NS':0.30,
        'BC':0.30,'NL':0.30,'PEI':0.30,'NB':0.30}

# Maximum capacity (MW)
Zbar = {'AB-South':400,'QC-South':300,'SK':300,'MB':250,'ON-East':350,'NS':150,'BC':350,'NL':200,'PEI':100,'NB':150}

# Capacity factor
r = {'AB-South':0.24,'QC-South':0.18,'SK':0.22,'MB':0.20,'ON-East':0.19,'NS':0.17,'BC':0.20,'NL':0.18,'PEI':0.19,'NB':0.18}

# Normal energy demand
d = {('Calgary','s1'):12, ('Winnipeg','s1'):9, ('Toronto','s1'):20, ('Montreal','s1'):18}
ps = {'s1':1.0}

# Disruptions
lam,r_k,phi,d_tilde = {},{},{},{}
for j in J:
    lam[(j,'k1')] = 0.25 if j in ['AB-South','SK'] else 0.15
    lam[(j,'k2')] = 0.10
    r_k[(j,'k1')] = 0.9 * r[j]
    r_k[(j,'k2')] = 0.5 * r[j]
    for m in M:
        phi[(j,m,'k1')] = 0.10
        phi[(j,m,'k2')] = 0.30 if (j=='NS' and m in ['Toronto','Montreal']) else 0.15
for m in M:
    d_tilde[(m,'k1')] = d[(m,'s1')]*1.0
    d_tilde[(m,'k2')] = d[(m,'s1')]*1.05

# Service levels and budget
beta = {m:0.95 for m in M}  # 5% shortage allowed
gamma = {m:0.85 for m in M}
B = 5e8  # Budget cap
L,U = 2,4  # Minimum and maximum number of active sites

# Energy transmission parameters
Ebar = {(j,m):180 if j in ['AB-South','ON-East'] else 140 for j in J for m in M}
M_E = Ebar.copy()
Ctrans = {(m,j):6 if (m=='Calgary' and j=='AB-South') else 12 for j in J for m in M}
eta = {(m,j):0.97 if (m=='Calgary' and j in ['AB-South','SK']) else 0.95 for j in J for m in M}
m = pyo.ConcreteModel()

m.J = pyo.Set(initialize=J)
m.M = pyo.Set(initialize=M)
m.S = pyo.Set(initialize=S)
m.K = pyo.Set(initialize=K)

# Variables
m.y = pyo.Var(m.J, within=pyo.Binary)
m.Z = pyo.Var(m.J, within=pyo.NonNegativeReals)
m.E_norm = pyo.Var(m.M,m.J,m.S, within=pyo.NonNegativeReals)
m.u_norm = pyo.Var(m.M,m.S, within=pyo.NonNegativeReals)
m.E_disr = pyo.Var(m.M,m.J,m.K, within=pyo.NonNegativeReals)
m.u_disr = pyo.Var(m.M,m.K, within=pyo.NonNegativeReals)
m.theta = pyo.Var(within=pyo.NonNegativeReals)

# Minimum site capacity if opened
m.min_cap_if_open = pyo.Constraint(m.J, rule=lambda model,j: model.Z[j]>=100.0*model.y[j])

# Objective functions
m.Z1 = pyo.Expression(rule=lambda model: sum(f[j]*model.y[j]+(1-Ssub[j])*c[j]*model.Z[j] for j in J))
m.Z2 = pyo.Expression(rule=lambda model: sum(model.u_norm[m_,s] for m_ in M for s in S))
m.Z3 = pyo.Expression(rule=lambda model: sum(model.theta for k in K))
w1,w2,w3 = 1.0,1e6,1e6
m.Obj = pyo.Objective(expr=w1*m.Z1+w2*m.Z2+w3*m.Z3, sense=pyo.minimize)

# Main constraints
m.cap_link = pyo.Constraint(m.J, rule=lambda model,j:model.Z[j]<=Zbar[j]*model.y[j])
m.gen_norm = pyo.Constraint(m.J,m.S, rule=lambda model,j,s: sum(m.E_norm[m_,j,s] for m_ in M)<=r[j]*m.Z[j])
m.trans_norm_cap = pyo.Constraint(m.J,m.M,m.S, rule=lambda model,j,m_,s: m.E_norm[m_,j,s]<=Ebar[(j,m_)])
m.flow_active_norm = pyo.Constraint(m.J,m.M,m.S, rule=lambda model,j,m_,s: m.E_norm[m_,j,s]<=M_E[(j,m_)]*m.y[j])
m.demand_balance_norm = pyo.Constraint(m.M,m.S, rule=lambda model,m_,s: sum(eta[(m_,j)]*m.E_norm[m_,j,s] for j in J)+m.u_norm[m_,s]==d[(m_,s)])
m.reliability = pyo.Constraint(m.M, rule=lambda model,m_: sum(m.u_norm[m_,s] for s in S) <= 0.05*sum(d[(m_,s)] for s in S))

m.gen_disr = pyo.Constraint(m.J,m.K, rule=lambda model,j,k: sum(m.E_disr[m_,j,k] for m_ in M)<=(1-lam[(j,k)])*r_k[(j,k)]*m.Z[j])
m.trans_disr_cap = pyo.Constraint(m.J,m.M,m.K, rule=lambda model,j,m_,k: m.E_disr[m_,j,k]<=(1-phi[(j,m_,k)])*Ebar[(j,m_)])
m.flow_active_disr = pyo.Constraint(m.J,m.M,m.K, rule=lambda model,j,m_,k: m.E_disr[m_,j,k]<=M_E[(j,m_)]*m.y[j])
m.demand_balance_disr = pyo.Constraint(m.M,m.K, rule=lambda model,m_,k: sum(eta[(m_,j)]*m.E_disr[m_,j,k] for j in J)+m.u_disr[m_,k]==d_tilde[(m_,k)])
m.theta_cap = pyo.Constraint(m.K, rule=lambda model,k: sum(m.u_disr[m_,k] for m_ in M)<=m.theta)

m.budget = pyo.Constraint(rule=lambda model: sum(f[j]*m.y[j]+(1-Ssub[j])*c[j]*m.Z[j] for j in J)<=B)
m.count_sites_low = pyo.Constraint(rule=lambda model: sum(m.y[j] for j in J)>=L)
m.count_sites_high = pyo.Constraint(rule=lambda model: sum(m.y[j] for j in J)<=U)

solver = pyo.SolverFactory('highs')
res = solver.solve(m, tee=True)
print(res.solver.status,res.solver.termination_condition)

# Save path in Windows (Documents)
excel_path = "C:/Users/ES117430/Documents/solar_run_report_final.xlsx"
