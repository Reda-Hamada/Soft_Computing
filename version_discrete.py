from itertools import count

import numpy as np
import matplotlib.pyplot as plt
# from KNN import KNN
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

data = load_breast_cancer()
X = data.data
y = data.target

x_scaler = MinMaxScaler()
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Objective Function.
def objFunction(si, D:int):

    si = np.array(si)

    if si.sum() == 0:
        return 1

    x_train_selected = x_train[:, si==1]
    x_test_selected = x_test[:, si==1]



    x_train_selected = x_scaler.fit_transform(x_train_selected)
    x_test_selected = x_scaler.transform(x_test_selected)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(x_train_selected, y_train)

    y_pred = model.predict(x_test_selected)
    accuracy = accuracy_score(y_test, y_pred)
    error = 1.0 - accuracy


    s = si.sum()
    f = 0.2 * error + (1-0.2) *(s/D)

    return f


# Initialization.
def initialization(NumberOfFeature, NumberOfSolutions,p):
    population = []
    while NumberOfSolutions > 0:
        solution_i = np.zeros(NumberOfFeature)
        for i in range(NumberOfFeature):
            if np.random.rand() <= p:
                solution_i[i] = 1
            else:
                solution_i[i] = 0

        if solution_i.sum() == 0:
            solution_i[np.random.randint(NumberOfFeature)] = 1

        # solution_i = [_ for _ in range(NumberOfFeature) if 1 <= p]
        population.append(solution_i)
        NumberOfSolutions -= 1

    return np.array(population)

#Fitness.
def fitness(population, D):
    fit = np.array([objFunction(sol, D) for sol in population])
    return fit

# def fitness(v, NumberOfSolutions):
#     fit = np.zeros(NumberOfSolutions)
#     bestfit = np.inf
#     for i in range(NumberOfSolutions):
#         fit[i] = objFunction(v[i])
#         if fit[i] < bestfit:
#             bestfit = fit[i]
#     return fit, bestfit


#Mutation.
def mutantVector(population,F, NumberOfSolutions):

    mutantVector = []
    #rs = []
    for i in range(NumberOfSolutions):
        r = []
        while len(r) < 3:
            randIdx = np.floor(np.random.rand()*NumberOfSolutions)
            if i != randIdx and randIdx not in r:
                r.append(randIdx)

        r1, r2, r3 = r
        si = np.array(population[int(r1)]+F*(population[int(r2)]-population[int(r3)]))
        si = 1/(1+np.exp(-si))

        for i in range(len(si)):
            if si[i] >=0.5:
                si[i] = 1
            else:
                si[i] = 0

        mutantVector.append(si.astype(int))
        # rs.append(r)

    return np.array(mutantVector)           #, np.arr

#Selection - Crossover
def selection(pop, mutant, cr, dimension, NumberOfSolutions):

    trialVector = []
    for i in range(NumberOfSolutions):
        trail = []
        j_rand = np.random.randint(0, dimension)

        for j in range(dimension):
            if np.random.rand() <= cr or j==j_rand:
                trail.append(mutant[i][j])
            else:
                trail.append(pop[i][j])
        trialVector.append(trail)

    fitPop = fitness(pop, dimension)
    fitTrial  = fitness(trialVector, dimension)

    for i in range(NumberOfSolutions):
        if fitTrial[i] < fitPop[i]:
            pop[i] = trialVector[i]

    fitpopupdated  = fitness(pop, dimension)
    return np.array(pop), fitpopupdated


if __name__ == '__main__':
    numberOfFeature = 30
    numberOfSolutions = 5
    cr = 0.5
    f = 0.8
    p = 0.5
    popu = initialization(numberOfFeature, numberOfSolutions, p)
    best_his = []
    best_solution_his = []
    best_select = []

    for i in range(200):
        mutant = mutantVector(popu, f, numberOfSolutions)
        new_pop, fit = selection(popu, mutant, cr, numberOfFeature, numberOfSolutions)
        popu = new_pop

        best_his.append(np.min(fit))
        best_solution_his.append(popu[np.argmin(fit)].copy())


    best_solution = best_solution_his[np.argmin(best_his)]


    plt.figure(figsize=(10, 6))
    plt.plot(best_his)
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness (Error + Complexity)')
    plt.title('Binary DE Convergence for Feature Selection')
    plt.grid(True)
    plt.show()



    # before feature selection
    X_train_all = x_scaler.fit_transform(x_train)
    X_test_all = x_scaler.transform(x_test)

    model_all = KNeighborsClassifier(n_neighbors=5)
    model_all.fit(X_train_all, y_train)
    y_pred_all = model_all.predict(X_test_all)
    acc_all = accuracy_score(y_test, y_pred_all)

    print(f"\n=== Results ===")
    print(f"All Features (30): Accuracy = {acc_all:.4f}")

    # after Feature Selection

    X_train_selected = x_train[:, best_solution == 1]
    X_test_selected = x_test[:, best_solution == 1]

    X_train_sel = x_scaler.fit_transform(x_train)
    X_test_sel = x_scaler.transform(x_test)

    model_sel = KNeighborsClassifier(n_neighbors=5)
    model_sel.fit(X_train_sel, y_train)
    y_pred_sel = model_sel.predict(X_test_sel)
    acc_sel = accuracy_score(y_test, y_pred_sel)

    print(f"Selected Features ({best_solution.sum()}): Accuracy = {acc_sel:.4f}")
    print(f"Improvement: {acc_sel - acc_all:.4f}")