namespace Synesis.Core.Helpers;

/// <summary>
/// Internal helpers for working with tensor shapes.
/// </summary>
internal static class TensorShapeHelpers
{
    /// <summary>Returns the total number of elements described by a tensor shape (product of its lengths).</summary>
    public static int ElementCount(ReadOnlySpan<nint> lengths)
    {
        int count = 1;
        
        foreach (var length in lengths)
            count *= (int)length;
        
        return count;
    }
}