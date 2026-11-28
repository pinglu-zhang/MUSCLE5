#pragma once
#include <vector>

class UClust;
class EACluster;

bool CudaRunUClust(UClust &u, const std::vector<unsigned> &order, unsigned maxRejects);
bool CudaRunEACluster(EACluster &ec, float minEA);
