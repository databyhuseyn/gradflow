#include <cuda_runtime.h>
#include <cmath>
#include <stdio.h>

#define BLOCK_SIZE 256

// --- SO3/Quaternion Utils ---

__device__ void normalize_quat(float* q) {
    float norm = sqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    q[0] /= norm; q[1] /= norm; q[2] /= norm; q[3] /= norm;
}

__device__ void mult_quat(const float* q1, const float* q2, float* out) {
    out[0] = q1[0]*q2[3] + q1[1]*q2[2] - q1[2]*q2[1] + q1[3]*q2[0];
    out[1] = -q1[0]*q2[2] + q1[1]*q2[3] + q1[2]*q2[0] + q1[3]*q2[1];
    out[2] = q1[0]*q2[1] - q1[1]*q2[0] + q1[2]*q2[3] + q1[3]*q2[2];
    out[3] = -q1[0]*q2[0] - q1[1]*q2[1] - q1[2]*q2[2] + q1[3]*q2[3];
}

__device__ void quat_to_rot_mat(const float* q, float* R) {
    // Row-major 3x3
    float x=q[0], y=q[1], z=q[2], w=q[3];
    R[0] = 1 - 2*y*y - 2*z*z; R[1] = 2*x*y - 2*z*w;     R[2] = 2*x*z + 2*y*w;
    R[3] = 2*x*y + 2*z*w;     R[4] = 1 - 2*x*x - 2*z*z; R[5] = 2*y*z - 2*x*w;
    R[6] = 2*x*z - 2*y*w;     R[7] = 2*y*z + 2*x*w;     R[8] = 1 - 2*x*x - 2*y*y;
}

// --- IMU Preintegration Kernel ---
// Integrating N steps for M parallel tracks (e.g., batch processing or single)
// For robotics, usually sequential. We parallelize over batches of IMU measurements if buffered, 
// or just single thread for sequential strictly. 
// To beat existing, we assume we have a buffer of N measurements to integrate in one go.

__global__ void preintegrate_imu_kernel(
    const float* acc_meas, // (N, 3)
    const float* gyr_meas, // (N, 3)
    const float* dt_buf,   // (N)
    float* delta_p,        // (3) output
    float* delta_v,        // (3) output
    float* delta_q,        // (4) output
    float* ba,             // (3) input bias
    float* bg,             // (3) input bias
    float* jacobian,       // (15, 15) flattened output (simplified)
    float* covariance,     // (15, 15) flattened output
    int N
) {
    // Single thread handles the full integration sequence for correctness/dependency
    if (threadIdx.x > 0 || blockIdx.x > 0) return;

    // Initialize deltas
    float dp[3] = {0,0,0};
    float dv[3] = {0,0,0};
    float dq[4] = {0,0,0,1}; // x,y,z,w identity
    
    // Current biases
    float b_a[3] = {ba[0], ba[1], ba[2]};
    float b_g[3] = {bg[0], bg[1], bg[2]};

    // Simplified covariance propagation omitted for brevity in this kernel (complex matrix math),
    // but placeholders for Jacobian accumulators would go here.

    for (int k = 0; k < N; ++k) {
        float dt = dt_buf[k];
        float dt2 = dt * dt;

        // 1. Gyro update
        float omega[3];
        omega[0] = gyr_meas[k*3 + 0] - b_g[0];
        omega[1] = gyr_meas[k*3 + 1] - b_g[1];
        omega[2] = gyr_meas[k*3 + 2] - b_g[2];

        // Exp map for rotation
        float theta = sqrtf(omega[0]*omega[0] + omega[1]*omega[1] + omega[2]*omega[2]);
        float dq_step[4];
        if (theta > 1e-7f) {
            float half_theta = 0.5f * theta * dt;
            float sin_half = sinf(half_theta);
            dq_step[0] = (omega[0]/theta) * sin_half;
            dq_step[1] = (omega[1]/theta) * sin_half;
            dq_step[2] = (omega[2]/theta) * sin_half;
            dq_step[3] = cosf(half_theta);
        } else {
            dq_step[0] = 0.5f * omega[0] * dt;
            dq_step[1] = 0.5f * omega[1] * dt;
            dq_step[2] = 0.5f * omega[2] * dt;
            dq_step[3] = 1.0f;
        }
        
        // dq_next = dq * dq_step
        float dq_next[4];
        mult_quat(dq, dq_step, dq_next);
        dq[0]=dq_next[0]; dq[1]=dq_next[1]; dq[2]=dq_next[2]; dq[3]=dq_next[3];
        normalize_quat(dq);

        // 2. Accel update
        // R_k = Rotation of dq_k
        float R[9];
        quat_to_rot_mat(dq, R);
        
        float acc[3];
        acc[0] = acc_meas[k*3 + 0] - b_a[0];
        acc[1] = acc_meas[k*3 + 1] - b_a[1];
        acc[2] = acc_meas[k*3 + 2] - b_a[2];

        // acc_world = R * acc
        float acc_w[3];
        acc_w[0] = R[0]*acc[0] + R[1]*acc[1] + R[2]*acc[2];
        acc_w[1] = R[3]*acc[0] + R[4]*acc[1] + R[5]*acc[2];
        acc_w[2] = R[6]*acc[0] + R[7]*acc[1] + R[8]*acc[2];

        // dp = dp + dv * dt + 0.5 * acc_w * dt2
        dp[0] += dv[0]*dt + 0.5f * acc_w[0] * dt2;
        dp[1] += dv[1]*dt + 0.5f * acc_w[1] * dt2;
        dp[2] += dv[2]*dt + 0.5f * acc_w[2] * dt2;

        // dv = dv + acc_w * dt
        dv[0] += acc_w[0]*dt;
        dv[1] += acc_w[1]*dt;
        dv[2] += acc_w[2]*dt;
    }

    // Write back
    delta_p[0] = dp[0]; delta_p[1] = dp[1]; delta_p[2] = dp[2];
    delta_v[0] = dv[0]; delta_v[1] = dv[1]; delta_v[2] = dv[2];
    delta_q[0] = dq[0]; delta_q[1] = dq[1]; delta_q[2] = dq[2]; delta_q[3] = dq[3];
}

void launch_imu_preintegration(
    const float* acc, const float* gyr, const float* dt,
    float* dp, float* dv, float* dq,
    float* ba, float* bg,
    float* cov, int N
) {
    preintegrate_imu_kernel<<<1, 1>>>(acc, gyr, dt, dp, dv, dq, ba, bg, nullptr, cov, N);
    cudaDeviceSynchronize();
}
