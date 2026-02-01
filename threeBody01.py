#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 21:04:31 2026

@author: pantoffel
"""
import scipy.integrate
import numpy as np
import matplotlib.pyplot as plt
import random

x1 = random.uniform(-5,5)
y1 = random.uniform(-5,5)

x2 = random.uniform(-5,5)
y2 = random.uniform(-5,5)

x3 = random.uniform(-5,5)
y3 = random.uniform(-5,5)

vx1 = random.uniform(-1,1)
vy1 = random.uniform(-1,1)

vx2 = random.uniform(-1,1)
vy2 = random.uniform(-1,1)

vx3 = random.uniform(-1,1)
vy3 = random.uniform(-1,1)
#each vector will have 2 positions co-ordinates and 2 velocity co-ordinates to
#simplyify calculations
b1_pos = np.array([x1,y1])
b2_pos = np.array([x2,y2])
b3_pos = np.array([x3,y3])

b1_vel = np.array([vx1,vy1])
b2_vel = np.array([vx2,vy2])
b3_vel = np.array([vx3,vy3])

b1_mass = 10
b2_mass = 10
b3_mass = 10
G = 1

def DisMag(v1,v2):
    diff = v1-v2
    return np.linalg.norm(diff)

  

def Gravity(m1,m2,r1,r2):
    return G*((m1*m2)/DisMag(r1,r2)**3)*(r2-r1) #Body 1 goes toward Body 2

print("Body 2 on Body 1 force: "+str(Gravity(b1_mass,b2_mass,b1_pos,b2_pos)))

#Acceleration of a body
def Acceleration(m2,m3,r1,r2,r3):
    return G*(m2*(r2-r1)/DisMag(r1,r2)**3 + m3*(r3-r1)/DisMag(r3,r1)**3)

print("acceleration of body 1: "+ str(Acceleration(b2_mass,b3_mass,b1_pos,b2_pos,b3_pos)))

#So according to Gemini, scipy needs a single list of all variables that are changing. So acceleration, position and velocity
#change. It probably needs those. Mass is constant.

y0 = np.concatenate([b1_pos,b2_pos,b3_pos,b1_vel,b2_vel,b3_vel]) #For scipy

def dydt(t,y):
    positions = y[0:6].reshape(3,2)
    velocities = y[6:12].reshape(3,2)
    
    #Calculate accelerations
    a1 = Acceleration(b2_mass, b3_mass, positions[0], positions[1], positions[2])
    a2 = Acceleration(b1_mass,b3_mass,positions[1],positions[0],positions[2])
    a3 = Acceleration(b1_mass,b2_mass,positions[2],positions[0],positions[1])
    
    change_in_pos = velocities.flatten()
    change_in_vel = np.concatenate([a1,a2,a3])
    
    return np.concatenate([change_in_pos, change_in_vel])

solution = scipy.integrate.solve_ivp(dydt, [0,10],y0,t_eval=np.linspace(0, 10, 1000))    

print(solution)


# --- 3. VISUALIZATION WITH EXPANDED TABLE ---

# Helper to format numbers nicely (e.g., "(1.23, -4.56)")
def fmt(x, y):
    return f"({x:.2f}, {y:.2f})"

# Extract Data
data = solution.y[0:6].reshape(3, 2, -1)

# Setup Figure
plt.figure(figsize=(9, 10)) # Made width 9 to fit the extra column
plt.subplots_adjust(bottom=0.35) # Reserve bottom 35% for the table

colors = ['red', 'blue', 'green']
names = ['Body 1', 'Body 2', 'Body 3']

# Draw Lines
for i in range(3):
    x_coords = data[i, 0, :]
    y_coords = data[i, 1, :]
    
    plt.plot(x_coords, y_coords, color=colors[i], label=names[i])
    plt.plot(x_coords[0], y_coords[0], 'o', color=colors[i]) # Start
    plt.plot(x_coords[-1], y_coords[-1], 'x', color=colors[i]) # End

# Create Table Data
cell_text = []
for i in range(3):
    # Get Start Position & Velocity directly from your variables
    if i == 0: pos, vel = b1_pos, b1_vel
    elif i == 1: pos, vel = b2_pos, b2_vel
    else: pos, vel = b3_pos, b3_vel
    
    # Get End Position from simulation data (index -1)
    end_x = data[i, 0, -1]
    end_y = data[i, 1, -1]
    
    row = [
        str(10), # Mass is constant 10
        fmt(pos[0], pos[1]),      # Start Pos
        fmt(vel[0], vel[1]),      # Start Vel
        fmt(end_x, end_y)         # End Pos <--- NEW!
    ]
    cell_text.append(row)

columns = ('Mass', 'Start Pos', 'Start Vel', 'End Pos')
rows = ['Body 1', 'Body 2', 'Body 3']

# Add Table
plt.table(cellText=cell_text,
          rowLabels=rows,
          colLabels=columns,
          rowColours=colors,
          loc='bottom',
          bbox=[0.0, -0.45, 1.0, 0.3]) # Adjusted height/position

# Final Polish
plt.title(f'Random 3-Body Simulation (G={G})')
plt.xlabel('X Position')
plt.ylabel('Y Position')
plt.legend()
plt.grid(True)
plt.axis('equal')

# Zoom Limits (Optional - prevents outliers from shrinking the view)
plt.xlim(-12, 12)
plt.ylim(-12, 12)

plt.show()