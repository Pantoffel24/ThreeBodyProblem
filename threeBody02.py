#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb  3 08:03:06 2026

@author: pantoffel
"""

import numpy as np
import matplotlib.pyplot as plt
import random
import pandas as pd

# x1 = random.uniform(-5,5)
# y1 = random.uniform(-5,5)

# x2 = random.uniform(-5,5)
# y2 = random.uniform(-5,5)

# x3 = random.uniform(-5,5)
# y3 = random.uniform(-5,5)

# vx1 = random.uniform(-1,1)
# vy1 = random.uniform(-1,1)

# vx2 = random.uniform(-1,1)
# vy2 = random.uniform(-1,1)

# vx3 = random.uniform(-1,1)
# vy3 = random.uniform(-1,1)

# 2. Specific Initial Positions
# (These look magic, but they balance the forces perfectly)
x1, y1 = 0.97000436, -0.24308753
x2, y2 = -0.97000436, 0.24308753
x3, y3 = 0.0, 0.0

# 3. Specific Initial Velocities
vx3, vy3 = -0.93240737, -0.86473146
vx1, vy1 = -vx3 / 2, -vy3 / 2
vx2, vy2 = -vx3 / 2, -vy3 / 2
#each vector will have 2 positions co-ordinates and 2 velocity co-ordinates to
#simplyify calculations
b1_pos = np.array([x1,y1])
b2_pos = np.array([x2,y2])
b3_pos = np.array([x3,y3])

b1_vel = np.array([vx1,vy1])
b2_vel = np.array([vx2,vy2])
b3_vel = np.array([vx3,vy3])

b1_mass = 1
b2_mass = 1
b3_mass = 1
G = 1

def DisMag(v1,v2):
    diff = v1-v2
    return np.linalg.norm(diff)

  

def Gravity(m1,m2,r1,r2):
    return G*((m1*m2)/DisMag(r1,r2)**3)*(r2-r1) #Body 1 goes toward Body 2



#Acceleration of a body
def Acceleration(m2,m3,r1,r2,r3):
    return G*(m2*(r2-r1)/DisMag(r1,r2)**3 + m3*(r3-r1)/DisMag(r3,r1)**3)

#this is all the stuff I made originally. The original version has some vibe coding. I want to do it all on my
#own

#Creating a vector that contains all the information of the initial state
y0 = np.array([x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3])
step = 0.01
time = np.arange(0,20,step)


#function to calculate k values
def k_values(b1_mass,b2_mass,b3_mass,b1_pos,b2_pos,b3_pos,b1_vel,b2_vel,b3_vel,step,Ac01,Ac02,Ac03):
    
    half_step = 0.5*step
    k1_1 = Ac01
    k1_2 = Ac02
    k1_3 = Ac03
    
    k1_vel_1 = b1_vel
    k1_vel_2 = b2_vel
    k1_vel_3 = b3_vel
    
    
    b1posNew = b1_pos + (k1_vel_1*half_step)
    b2posNew = b2_pos + (k1_vel_2*half_step)
    b3posNew = b3_pos + (k1_vel_3*half_step)
    
    k2_vel_1 = b1_vel + (k1_1*half_step)
    k2_vel_2 = b2_vel + (k1_2*half_step)
    k2_vel_3 = b3_vel + (k1_3*half_step)
    
    k2_1 = Acceleration(b2_mass,b3_mass,b1posNew,b2posNew,b3posNew)
    k2_2 = Acceleration(b1_mass, b3_mass, b2posNew, b1posNew, b3posNew)
    k2_3 = Acceleration(b1_mass,b2_mass,b3posNew,b1posNew,b2posNew)
    
    
    
    b1posNew = b1_pos + (k2_vel_1*half_step)
    b2posNew = b2_pos + (k2_vel_2*half_step)
    b3posNew = b3_pos + (k2_vel_3*half_step)
    
    k3_vel_1 = k1_vel_1 + (k2_1*half_step)
    k3_vel_2 = k1_vel_2 + (k2_2*half_step)
    k3_vel_3 = k1_vel_3 + (k2_3*half_step)
    
    
    k3_1 = Acceleration(b2_mass,b3_mass,b1posNew,b2posNew,b3posNew)
    k3_2 = Acceleration(b1_mass, b3_mass, b2posNew, b1posNew, b3posNew)
    k3_3 = Acceleration(b1_mass,b2_mass,b3posNew,b1posNew,b2posNew)
    
    
    
    b1posNew = b1_pos + (k3_vel_1*step)
    b2posNew = b2_pos + (k3_vel_2*step)
    b3posNew = b3_pos + (k3_vel_3*step)
    
    k4_vel_1 = k1_vel_1 + (k3_1*step)
    k4_vel_2 = k1_vel_2 + (k3_2*step)
    k4_vel_3 = k1_vel_3 + (k3_3*step)
    
    
    k4_1 = Acceleration(b2_mass,b3_mass,b1posNew,b2posNew,b3posNew)
    k4_2 = Acceleration(b1_mass, b3_mass, b2posNew, b1posNew, b3posNew)
    k4_3 = Acceleration(b1_mass,b2_mass,b3posNew,b1posNew,b2posNew)

    accel_Ks = np.array([k1_1, k2_1, k3_1, k4_1, 
                         k1_2, k2_2, k3_2, k4_2, 
                         k1_3, k2_3, k3_3, k4_3])
    
    # 2. Create the Velocity Array (ADD THIS!)
    # This stores the slopes needed to update Position
    vel_Ks = np.array([k1_vel_1, k2_vel_1, k3_vel_1, k4_vel_1,
                       k1_vel_2, k2_vel_2, k3_vel_2, k4_vel_2,
                       k1_vel_3, k2_vel_3, k3_vel_3, k4_vel_3])
    
    # 3. Return BOTH
    return accel_Ks, vel_Ks

def Runge_Kutta(y0,time,step,b1_mass,b2_mass,b3_mass):
    #We are calculating this for each body. This method should be called each time
    #We need to calculate the k values, to do that we need to calculate the acceleration. Extract positions
    positionsInitial = y0[:6]
    velocityInitial = y0[6:]
    
    b1_pos = positionsInitial[0:2]
    b2_pos = positionsInitial[2:4]
    b3_pos = positionsInitial[4:6]
    
    b1_vel = velocityInitial[0:2]
    b2_vel = velocityInitial[2:4]
    b3_vel = velocityInitial[4:6]
    
    velocityArr = []
    accelerationArr = []
    
    velocity_k_body1 = []
    velocity_k_body2 = []
    velocity_k_body3 = []
    
    acceleration_k_body1 = []
    acceleration_k_body2 = []
    acceleration_k_body3 = []
    
    #Calculate initial acceleration:
    #Body 1
    Ac01 = Acceleration(b2_mass,b3_mass,b1_pos,b2_pos,b3_pos)
    #Body 2
    Ac02 = Acceleration(b1_mass,b3_mass,b2_pos,b1_pos,b3_pos)
    #Body3
    Ac03 = Acceleration(b1_mass,b2_mass,b3_pos,b1_pos,b2_pos)
    
    
    #With the initial function place, we can now start calculating k values
    # I need to calculate each of the k values for each body
    accelerationArr,velocityArr = k_values(b1_mass,b2_mass,b3_mass,b1_pos,b2_pos,b3_pos,b1_vel,b2_vel,b3_vel,step,Ac01,Ac02,Ac03)
    
    velocity_k_body1 = velocityArr[0:4]
    velocity_k_body2 = velocityArr[4:8]
    velocity_k_body3 = velocityArr[8:12]
    
    acceleration_k_body1 = accelerationArr[0:4]
    acceleration_k_body2 = accelerationArr[4:8]
    acceleration_k_body3 = accelerationArr[8:12]
    
    #Estimating velocity for the next moment for body 1
    Ve11 = b1_vel + (step/6)*(acceleration_k_body1[0]+2*acceleration_k_body1[1]+2*acceleration_k_body1[2]+acceleration_k_body1[3])
    Ve12 = b2_vel + (step/6)*(acceleration_k_body2[0]+2*acceleration_k_body2[1]+2*acceleration_k_body2[2]+acceleration_k_body2[3])
    Ve13 = b3_vel + (step/6)*(acceleration_k_body3[0]+2*acceleration_k_body3[1]+2*acceleration_k_body3[2]+acceleration_k_body3[3])
    
    Pos11 = b1_pos + (step/6)*(velocity_k_body1[0]+2*velocity_k_body1[1] + 2*velocity_k_body1[2]+velocity_k_body1[3])
    Pos12 = b2_pos + (step/6)*(velocity_k_body2[0]+2*velocity_k_body2[1] + 2*velocity_k_body2[2]+velocity_k_body2[3])
    Pos13 = b3_pos + (step/6)*(velocity_k_body3[0]+2*velocity_k_body3[1] + 2*velocity_k_body3[2]+velocity_k_body3[3])
    
    yNew = np.concatenate((Pos11,Pos12,Pos13,Ve11,Ve12,Ve13))
    
    return yNew




#Apparently using a list is faster than populating a csv in a for loop
simulationData = []

for t in time:
    currentRow = np.insert(y0,0,t)
    simulationData.append(currentRow)
    
    y_next = Runge_Kutta(y0, t, step, b1_mass, b2_mass, b3_mass)
    print("Calculated Runge Kutta value: ")
    print(y_next)
    
    y0 = y_next
    
datafile = pd.DataFrame(simulationData,columns = ['t','x1','y1','x2','y2','x3','y3','vx1','vy1','vx2','vy2','vx3','vy3'])
datafile.to_csv('three_body_solution.csv',index = False)
print('Simulation complete and stored onto a csv file')


    
plt.figure(figsize = (10,10))
plt.plot(datafile['x1'],datafile['y1'],label = 'body 1')
plt.plot(datafile['x2'],datafile['y2'],label = 'body 2')
plt.plot(datafile['x3'],datafile['y3'],label = 'body 3')
plt.legend()
plt.title('Three body problem simulation')
plt.xlabel('X position')
plt.ylabel('Y position')
plt.grid(True)
plt.show()    
    
    