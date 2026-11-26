using System.Numerics.Tensors;

namespace Synesis.Core.Data;

/// <summary>
/// Splits a dataset into training and test subsets.
/// </summary>
public class DataSplitter
{
    /// <summary>
    /// Randomly shuffles the samples and splits them into a training and a test set,
    /// keeping each input row paired with its target row.
    /// </summary>
    /// <param name="inputs">Input tensor of shape <c>[samples, inputFeatures]</c>.</param>
    /// <param name="targets">Target tensor of shape <c>[samples, targetFeatures]</c>.</param>
    /// <param name="testFraction">
    /// Fraction of samples placed in the test set (rounded down). Defaults to 0.2.
    /// </param>
    /// <param name="random">Random source used for shuffling; defaults to <see cref="Random.Shared"/>.
    /// Pass a seeded instance for reproducible splits.</param>
    /// <returns>The training and test inputs/targets, each as a 2D tensor.</returns>
    public static (Tensor<float> TrainInputs, Tensor<float> TrainTargets,
        Tensor<float> TestInputs, Tensor<float> TestTargets)
        Split(Tensor<float> inputs, Tensor<float> targets, float testFraction = 0.2f, Random? random = null)
    {
        random ??= Random.Shared;

        int sampleCount = (int)inputs.Lengths[0];
        int inputFeatures = (int)inputs.Lengths[1];
        int targetFeatures = (int)targets.Lengths[1];

        var inputFlat = new float[sampleCount * inputFeatures];
        inputs.FlattenTo(inputFlat);
        var targetFlat = new float[sampleCount * targetFeatures];
        targets.FlattenTo(targetFlat);

        var indices = Enumerable.Range(0, sampleCount).ToArray();
        Shuffle(indices, random);

        int testCount = (int)(sampleCount * testFraction);
        int trainCount = sampleCount - testCount;

        return (
            Tensor.Create<float>(Gather(inputFlat, indices, 0, trainCount, inputFeatures), [(nint)trainCount, (nint)inputFeatures]),
            Tensor.Create<float>(Gather(targetFlat, indices, 0, trainCount, targetFeatures), [(nint)trainCount, (nint)targetFeatures]),
            Tensor.Create<float>(Gather(inputFlat, indices, trainCount, testCount, inputFeatures), [(nint)testCount, (nint)inputFeatures]),
            Tensor.Create<float>(Gather(targetFlat, indices, trainCount, testCount, targetFeatures), [(nint)testCount, (nint)targetFeatures])
        );
    }
    
    /// <summary>
    /// Copies <paramref name="count"/> rows, chosen by <c>indices[start..start+count)</c>,
    /// from a row-major <paramref name="source"/> buffer into a new contiguous buffer.
    /// </summary>
    private static float[] Gather(float[] source, int[] indices, int start, int count, int featureSize)
    {
        var result = new float[count * featureSize];
        for (int i = 0; i < count; i++)
        {
            int sourceIndex = indices[start + i];
            Array.Copy(source, sourceIndex * featureSize, result, i * featureSize, featureSize);
        }
        return result;
    }

    // In-place Fisher–Yates shuffle.
    private static void Shuffle(int[] array, Random random)
    {
        for (int i = array.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (array[i], array[j]) = (array[j], array[i]);
        }
    }
}