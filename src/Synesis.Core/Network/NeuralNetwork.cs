using System.Numerics.Tensors;
using Synesis.Core.Activations;
using Synesis.Core.Layers;
using Synesis.Core.Losses;
using Synesis.Core.Optimizers;

namespace Synesis.Core.Network;

/// <summary>
/// A sequential feed-forward neural network: an ordered stack of <see cref="ILayer"/>s trained
/// with mini-batch gradient descent.
/// </summary>
/// <example>
/// <code>
/// var net = new NeuralNetwork(new SoftmaxCrossEntropyLoss(), new Adam())
///     .AddLayer(new DenseLayer(13, 16, new HeInitializer()))
///     .AddLayer(new ActivationLayer(new ReLU()))
///     .AddLayer(new DenseLayer(16, 3, new XavierInitializer()));
///
/// var history = net.Train(inputs, targets, epochs: 100, batchSize: 16);
/// var predictions = net.Predict(testInputs);
/// </code>
/// </example>
public sealed class NeuralNetwork
{
    private readonly List<ILayer> _layers = [];
    private readonly ILossFunction _loss;
    private readonly IOptimizer _optimizer;
    private readonly IActivationFunction? _predictionActivation;
    
    /// <summary>
    /// Raised at the end of every training epoch with the zero-based epoch index and the
    /// average batch loss for that epoch. Useful for logging progress.
    /// </summary>
    public event Action<int, float>? EpochCompleted;

    /// <summary>The layers of the network, in forward order.</summary>
    public IReadOnlyList<ILayer> Layers => _layers;

    /// <param name="loss">Loss function minimized during training.</param>
    /// <param name="optimizer">Optimizer that applies the gradients to each layer's parameters.</param>
    /// <param name="predictionActivation">
    /// Optional activation applied to the output in <see cref="Predict"/> only (never during training).
    /// Use it when the loss works on raw outputs, e.g. pass <see cref="Softmax"/> together with
    /// <see cref="SoftmaxCrossEntropyLoss"/> to get class probabilities from <see cref="Predict"/>.
    /// </param>
    public NeuralNetwork(ILossFunction loss, IOptimizer optimizer, IActivationFunction? predictionActivation = null)
    {
        _loss = loss;
        _optimizer = optimizer;
        _predictionActivation = predictionActivation;
    }

    /// <summary>Appends a layer to the end of the network.</summary>
    /// <returns>This instance, to allow fluent chaining.</returns>
    public NeuralNetwork AddLayer(ILayer layer)
    {
        _layers.Add(layer);
        return this;
    }

    /// <summary>
    /// Runs a forward pass in inference mode (e.g. dropout disabled) and applies the optional
    /// prediction activation.
    /// </summary>
    /// <param name="input">Input batch of shape <c>[samples, features]</c>.</param>
    /// <returns>The network output for each sample.</returns>
    public Tensor<float> Predict(Tensor<float> input)
    {
        var current = input;

        foreach (var layer in _layers)
            current = layer.Forward(current, isTraining: false);
        
        return _predictionActivation is null ? current : _predictionActivation.Forward(current);
    }

    /// <summary>
    /// Trains the network using mini-batch gradient descent.
    /// </summary>
    /// <param name="inputs">Training inputs of shape <c>[samples, inputFeatures]</c>.</param>
    /// <param name="targets">Training targets of shape <c>[samples, targetFeatures]</c>.</param>
    /// <param name="epochs">Number of full passes over the training data.</param>
    /// <param name="batchSize">Number of samples per gradient update. The last batch may be smaller.</param>
    /// <param name="random">Random source used for shuffling; defaults to <see cref="Random.Shared"/>.</param>
    /// <param name="shuffle">Whether to reshuffle the sample order at the start of every epoch.</param>
    /// <returns>The average loss recorded for each epoch.</returns>
    public TrainingHistory Train(Tensor<float> inputs, Tensor<float> targets, int epochs, int batchSize,
        Random? random = null, bool shuffle = true)
    {
        random ??= Random.Shared;
        var history = new TrainingHistory();
        
        int sampleCount = (int)inputs.Lengths[0];
        int inputFeatures = (int)inputs.Lengths[1];
        int targetFeatures = (int)targets.Lengths[1];
        
        var inputFlat = new float[sampleCount * inputFeatures];
        inputs.FlattenTo(inputFlat);
        var targetFlat = new float[sampleCount * targetFeatures];
        targets.FlattenTo(targetFlat);
        
        var indices = Enumerable.Range(0, sampleCount).ToArray();

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            if (shuffle)
                Shuffle(indices, random);
            
            float epochLossSum = 0f;
            int batchCount = 0;

            for (int start = 0; start < sampleCount; start += batchSize)
            {
                int currentBatchSize = Math.Min(batchSize, sampleCount - start);
                
                var batchInput = GatherBatch(inputFlat, indices, start, currentBatchSize, inputFeatures);
                var batchTarget = GatherBatch(targetFlat, indices, start, currentBatchSize, targetFeatures);
                
                var inputTensor = Tensor.Create<float>(batchInput, [(nint)currentBatchSize, (nint)inputFeatures]);
                var targetTensor = Tensor.Create<float>(batchTarget, [(nint)currentBatchSize, (nint)targetFeatures]);
                
                var predictions = inputTensor;
                foreach (var layer in _layers)
                    predictions = layer.Forward(predictions, isTraining: true);
                
                epochLossSum += _loss.Compute(predictions, targetTensor);
                batchCount++;
                
                var grad = _loss.Gradient(predictions, targetTensor);
                for (int i = _layers.Count - 1; i >= 0; i--)
                    grad = _layers[i].Backward(grad);
                
                foreach (var layer in _layers)
                    layer.UpdateParameters(_optimizer);
            }
            
            float avgLoss = epochLossSum / batchCount;
            history.RecordEpoch(epoch, avgLoss);
            
            EpochCompleted?.Invoke(epoch, avgLoss);
        }
        
        return history;
    }
    
    /// <summary>
    /// Copies the rows selected by <c>indices[start..start+count)</c> from the row-major
    /// <paramref name="source"/> buffer into a new contiguous batch buffer.
    /// </summary>
    private static float[] GatherBatch(float[] source, int[] indices, int start, int count, int featureSize)
    {
        var batch = new float[count * featureSize];
        
        for (int i = 0; i < count; i++)
        {
            int sourceIndex = indices[start + i];
            Array.Copy(source, sourceIndex * featureSize, batch, i * featureSize, featureSize);
        }
        
        return batch;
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