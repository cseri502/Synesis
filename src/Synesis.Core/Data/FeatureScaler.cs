namespace Synesis.Core.Data;

/// <summary>
/// Feature normalization utilities.
/// </summary>
public static class FeatureScaler
{
    /// <summary>
    /// Standardizes each feature column to zero mean and unit variance (z-score), in place.
    /// </summary>
    /// <remarks>
    /// Uses the population standard deviation. Columns with (near-)zero variance are divided by
    /// <c>1e-8</c> instead of zero to avoid producing NaNs.
    /// The statistics are computed from <paramref name="flatData"/> itself and are not returned,
    /// so the same scaling cannot currently be re-applied to unseen data.
    /// </remarks>
    /// <param name="flatData">Row-major data of length <c>sampleCount * featureCount</c>.</param>
    /// <param name="sampleCount">Number of rows (samples).</param>
    /// <param name="featureCount">Number of columns (features).</param>
    public static void StandardizeInPlace(float[] flatData, int sampleCount, int featureCount)
    {
        for (int col = 0; col < featureCount; col++)
        {
            float mean = 0f;
            for (int row = 0; row < sampleCount; row++)
                mean += flatData[row * featureCount + col];
            
            mean /= sampleCount;
            
            float variance = 0f;
            for (int row = 0; row < sampleCount; row++)
            {
                float diff = flatData[row * featureCount + col] - mean;
                variance += diff * diff;
            }
            
            float std = MathF.Sqrt(variance / sampleCount);
            if (std < 1e-8f)
                std = 1e-8f;

            for (int row = 0; row < sampleCount; row++)
                flatData[row * featureCount + col] = (flatData[row * featureCount + col] - mean) / std;
        }
    }
}