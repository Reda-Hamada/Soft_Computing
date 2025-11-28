from unittest import findTestCases

import numpy as np
import random

# sales man problem
city =[[0, 4, 2, 9],
       [4, 0, 7, 5],
       [2, 7, 0, 4],
       [9, 5, 4, 0]]

def initialization(pop_size):
    population = []
    for i in range(pop_size):
        path = [1, 2, 3, 4]
        random.shuffle(path)
        path.append(path[0])
        population.append(path)
    return np.array(population)


def fitness(population):
    objFun = []
    for i in range(len(population)):
        path = population[i]  # [1 2 3 4 1]
        cost = 0
        for j in range(4):
            cost += city[path[j]-1][path[j+1]-1]
        objFun.append(cost)
    #fit = ((max(objFun) * len(population)) / sum(objFun)) - (np.array(objFun)*len(population)/sum(objFun))
    fit = 1 / (np.array(objFun )+ 1)
    return fit

def selection(fit, pop, pop_size):
    fit = np.array(fit)
    total_fitness = sum(fit)

    prop = fit / total_fitness
    cumulative_prob = np.cumsum(prop)

    spacing = 1 / pop_size
    r = random.uniform(0, spacing)

    idx_select = []
    ptr = [r]
    for i in range(pop_size-1):
        ptr.append(ptr[i] + spacing)

    for i in range(len(ptr)):
        for j in range(len(cumulative_prob)):
            if ptr[i] < cumulative_prob[j]:
                idx_select.append(i)
                break

    return idx_select

def fill_child(child, parent, start_pos):
    pos = start_pos
    for i in range(len(parent)):
        idx = (start_pos + i) % len(parent)
        if parent[idx] not in child:
            while child[pos % len(child)] != -1:
                pos += 1
            child[pos % len(child)] = parent[idx]

def crossover(pop, selected, crossover_rate=0.8):
    new_pop = []

    for i in range(0, len(selected), 2):
        if i + 1 < len(selected):
            if random.random() < crossover_rate:
                p1 = pop[selected[i]].copy()
                p2 = pop[selected[i + 1]].copy()

                point1 = random.randint(0, len(p1) - 2)
                point2 = random.randint(point1 + 1, len(p1))

                child1 = [-1] * len(p1)
                child2 = [-1] * len(p2)

                child1[point1:point2] = p1[point1:point2]
                child2[point1:point2] = p2[point1:point2]

                fill_child(child1, p2, point2)
                fill_child(child2, p1, point2)

                new_pop.append(child1)
                new_pop.append(child2)
            else:
                new_pop.append(pop[selected[i]].copy())
                new_pop.append(pop[selected[i + 1]].copy())
        else:
            new_pop.append(pop[selected[i]].copy())

    return new_pop

def mutation(pop, mutation_rate=0.01):
    for i in range(len(pop)):
        if random.random() < mutation_rate:
            a = random.randint(0, len(pop[i])-1)
            b = random.randint(0, len(pop[i])-1)
            while a==b:
                b = random.randint(0, len(pop[i])-1)

            pop[i][a], pop[i][b] = pop[i][b], pop[i][a]


def genetic(size, epochs=100, mutation_rate=0.01, crossover_rate=0.8):
    pop = initialization(size)

    for i in range(epochs):
        fit = fitness(pop)
        selected = selection(fit, pop, size)
        offspring = crossover(pop, selected, crossover_rate)
        mutation(offspring, mutation_rate)
        pop = np.array(offspring)

    return pop


if __name__ == '__main__':
    final_pop = genetic(10)
    fit = fitness(final_pop)
    print(min(fit))
    print()
    print(final_pop)