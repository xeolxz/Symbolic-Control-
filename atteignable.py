def Preq(R, Q,g,sigma):
    R_1 = set()
    for i in Q :
        for j in sigma :
            if(set(g(i,j)) and set(g(i,j))<= R) :
                R_1.add(i)
                break 
    return R_1
# Les etats: 0 1 2 3 4 ,ou 0 est le point de depart 
Qs = [0,1,2,3] # les etats  q'on peut acceder 
Sigma = [0,1,2,3,4] # ensemble des commandes 
def atteignabilite(Qa,Q, g,sigma):
    R = set(Qa)
    Qa = set(Qa)
    while True:
        R_1 = Qa | Preq(R,Q, g,sigma)
        if R_1 == R :
            break 
        R = R_1 
    return R

def surete(Qs,Q, g,sigma):
    R = set(Qs)
    Qs = set(Qs )
    while True:
        R_1 = Qs & Preq(R,Q, g,sigma)
        if R_1 == R :
            break 
        R = R_1 
    return R