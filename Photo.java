import java.io.*;
import java.awt.image.*;
import javax.imageio.ImageIO;
public class Photo{
    double[] ans;
    double[] input;
    public Photo(double[] input, double[] ans){
        this.input = input;
        this.ans = ans;
    }
    public Photo(File file, double[] ans) throws Exception{
        this.ans = ans;
        input = NeuralNetwork.linearlize(NeuralNetwork.convertToUseable(ImageIO.read((file))));
    }
}