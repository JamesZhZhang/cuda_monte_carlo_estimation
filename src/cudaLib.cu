
#include "cudaLib.cuh"
#include "cpuLib.h"

inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort)
{
	if (code != cudaSuccess) 
	{
		fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
		if (abort) exit(code);
	}
}

__global__ 
void saxpy_gpu (float* x, float* y, float scale, int size) {
	//Get thread index
	int idx = blockIdx.x * blockDim.x + threadIdx.x;

	//Vectorized saxpy
	if(idx<size) y[idx] = scale * x[idx] + y[idx];
}

int runGpuSaxpy(int vectorSize) {

	std::cout << "Hello GPU Saxpy!\n";

	//Seed random
	std::random_device rd;
	std::mt19937 gen(rd());
	std::uniform_real_distribution<float> dis(0.0f, 10.0f); //Because distribution range isn't defined anywhere we statically define 0-10

	//Declare vectors
	std::vector<float> x(vectorSize);
    std::vector<float> y(vectorSize);
	float *x_d, *y_d, scale;

	//Fill vectors
	for (int i = 0; i < vectorSize; ++i) {
		x[i] = dis(gen);
		y[i] = dis(gen);
	}
	scale = dis(gen);

	//Create memory
	int size_bytes = vectorSize * sizeof(float);
	cudaMalloc((void**)&x_d, size_bytes);
	cudaMemcpy(x_d, x.data(), size_bytes, cudaMemcpyHostToDevice);
	cudaMalloc((void**)&y_d, size_bytes);
	cudaMemcpy(y_d, y.data(), size_bytes, cudaMemcpyHostToDevice);

	int blockSize = 256; // because lab1.cuh is not included, it is assumed we define blockSize here
	int gridSize = (vectorSize + blockSize - 1) / blockSize;
	saxpy_gpu<<<gridSize, blockSize>>>(x_d, y_d, scale, vectorSize);
	cudaDeviceSynchronize();

	// Debugging - TO REMOVE LATER
	//std::vector<float> y_result(vectorSize);
	//cudaMemcpy(y_result.data(), y_d, size_bytes, cudaMemcpyDeviceToHost);
	//int errorCount = verifyVector(x.data(), y.data(), y_result.data(), scale, vectorSize);
    //std::cout << "Error count: " << errorCount << "\n";

	//Free memory
	cudaFree(x_d);
	cudaFree(y_d);

	return 0;
}

/* 
 Some helpful definitions

 generateThreadCount is the number of threads spawned initially. Each thread is responsible for sampleSize points. 
 *pSums is a pointer to an array that holds the number of 'hit' points for each thread. The length of this array is pSumSize.

 reduceThreadCount is the number of threads used to reduce the partial sums.
 *totals is a pointer to an array that holds reduced values.
 reduceSize is the number of partial sums that each reduceThreadCount reduces.

*/

__global__
void generatePoints (uint64_t * pSums, uint64_t pSumSize, uint64_t sampleSize) {
	//Get thread index
	int threadId = blockIdx.x * blockDim.x + threadIdx.x;
	if (threadId < pSumSize) {
		uint64_t count = 0;

		// Setup RNG - taken from assignment PDF
		curandState_t rng;
		curand_init(clock64(), threadId, 0, &rng);

		//Generate points and count hits
		for (int i = 0; i < sampleSize; ++i) {

			float x_d = curand_uniform(&rng);
			float y_d = curand_uniform(&rng);

			//Point distance check
			if ( int(x_d * x_d + y_d * y_d) == 0 ) {
				++count;
			}
		}
		pSums[threadId] = count;
	}
}

__global__ 
void reduceCounts (uint64_t * pSums, uint64_t * totals, uint64_t pSumSize, uint64_t reduceSize) {
	//	Insert code here
}

int runGpuMCPi (uint64_t generateThreadCount, uint64_t sampleSize, 
	uint64_t reduceThreadCount, uint64_t reduceSize) {

	//  Check CUDA device presence
	int numDev;
	cudaGetDeviceCount(&numDev);
	if (numDev < 1) {
		std::cout << "CUDA device missing!\n";
		return -1;
	}

	auto tStart = std::chrono::high_resolution_clock::now();
		
	float approxPi = estimatePi(generateThreadCount, sampleSize, 
		reduceThreadCount, reduceSize);
	
	std::cout << "Estimated Pi = " << approxPi << "\n";

	auto tEnd= std::chrono::high_resolution_clock::now();

	std::chrono::duration<double> time_span = (tEnd- tStart);
	std::cout << "It took " << time_span.count() << " seconds.";

	return 0;
}

double estimatePi(uint64_t generateThreadCount, uint64_t sampleSize, 
	uint64_t reduceThreadCount, uint64_t reduceSize) {
	
	double approxPi = 0;

	//Declare vector
	std::vector<uint64_t> pSums(generateThreadCount);
	uint64_t * pSums_d;
	
	//Create memory
	cudaMalloc((void**)&pSums_d, generateThreadCount * sizeof(uint64_t));
	cudaMemcpy(pSums_d, pSums.data(), generateThreadCount * sizeof(uint64_t), cudaMemcpyHostToDevice);

	int blockSize = 1024; // because lab1.cuh is not included, it is assumed we define blockSize here
	int gridSize = (generateThreadCount + blockSize - 1) / blockSize;
	generatePoints<<<gridSize, blockSize>>>(pSums_d, generateThreadCount, sampleSize);
	cudaDeviceSynchronize();

	cudaMemcpy(pSums.data(), pSums_d, generateThreadCount * sizeof(uint64_t), cudaMemcpyDeviceToHost);

	//Sum all hits
	uint64_t totalHitCount = 0;
	for (uint16_t i = 0; i < generateThreadCount; ++i) {
		totalHitCount += pSums[i];
	}

	//Calculate Pi
	approxPi = 4.0 * ((double)totalHitCount / sampleSize) / generateThreadCount;

	return approxPi;
}